## User Story 
When trying to plan a trip within a friend group, I want a tool that takes everyone’s preferences and creates an itinerary that we are all happy with, so we can save time and avoid unnecessary arguments. I also want everyone to be able to share private data to the tool to improve the itinerary, while still keeping that data private to me and from my friends.


## Design

```text
    Xx   Xx   Xx   Xx   Xx   ← at most 5 users (X) in one group with their respective negotiator agent (x)
    ↓    ↓    ↓    ↓    ↓
 ____________________________________________       ____________________________________________
|                                            |     |                                            |
|  1.) The agent asks each user to enter     |     |  JSON data (read access to information     |
|     their needs and desires for the trip   |     |  about potential travel destinations)      |
|     (each has their own private chat)      | ─── |  User described preferences with free      |
|     to create user profiles                |     |  text, agent structures in JSON, user      |
|                                            |     |  reviews structured profile & marks        | 
|                                            |     |  private fields.                           |
|____________________________________________|     |____________________________________________|
    ↓    ↓    ↓    ↓    ↓
 ____________________________________________       ____________________________________________
|                                            |     |                                            |
|  2.) Code deterministically checks if      |     |  If no overlap, finish and state the       |
|     the trip is possible under the         | ──→ |  reasoning (the specific constraint        |
|     non-negotiable conditions (location,   |     |  and user with said constraint).           |
|     budget, dates)                         |     |                                            |
|____________________________________________|     |____________________________________________|
    ↓    ↓    ↓    ↓    ↓
 ____________________________________________       ____________________________________________
|                                            |     |                                            |
|  3.) The agents begin negotiating with     |     |  1. A mediator agent gives at most 3       |
|     the mediator agent on the final        | ─── |     itinerary options                      |
|     itinerary for at most 3 rounds or      | ─── |  2. Each personal agent reviews and        |
|     150 seconds (whichever happens first)  | ─── |     responds to each option and returns a  |
|                                            | ─── |     satisfaction score, objections, and    |
|                                            |     |     compromises                            |
|                                            |     |  3. The mediator agent can follow up with  |
|                                            |     |     questions for specific users           |
|                                            |     |  4. A judge agent scores the itineraries   |
|____________________________________________|     |____________________________________________|
    ↓    ↓    ↓    ↓    ↓                                               ↓ ↑
 ____________________________________________       ____________________________________________
|                                            |     |                                            |
|  4.) The cycle repeats until an itinerary  |     |  If there's an itinerary that pleases      |
|     passes, or until it chooses the best   |     |  everyone, finish. Otherwise, it will      |
|     one with the most happy people and     |     |  judge the itineraries and return          |
|     the least amount of disapproval after  |     |  feedback for revisions.                   |
|     the 3rd round                          |     |                                            |
|____________________________________________|     |____________________________________________|
    ↓
The final itinerary, with each user's satisfaction score and documented compromises (traced in Langfuse)
```

## Evaluation
We will create synthetic groups of sample travelers. Each synthetic traveler will be given hidden scores for how much they like each activity and type of lodging, and the traveler agents will only see a written description of those preferences. After each run, code will use these hidden scores to calculate how satisfied each traveler is with the final itinerary. We will compare this against the best possible itinerary for the least satisfied traveler, which is found by checking every option. A group passes only if, across k repeated runs, every run meets all hard constraints and the least satisfied traveler stays above a minimum satisfaction threshold. We will also ensure that no private field appears in another traveler agent’s context or in a shared space in general. As for the initial intake step, we will prepare a small set of text descriptions with the expected parsed fields that will be checked deterministically. We also run experiments to ensure the approach is effective and working. With the same groups and data as before, one experiment will have one traveler agent set to an assertive persona. The goal here will be to see if that traveler’s satisfaction rank goes up compared to the neutral default run. We will also run an experiment to test the single agent baseline, which is an agent with access to everyone's profile and creates the itinerary. Ultimately, all of these checks should be able to cover and test the entire pipeline.

## Token Cost 
Every run starts with one intake call per traveler. After that, each negotiation round makes one call per traveler agent, one for the mediator, and any follow-up questions the mediator asks. Langfuse will give us the average tokens and cost per run. 

## Metrics 
pass rate, worst vs. best possible score, range of scores, rounds to agreement, deadlock rate, privacy leak rate, latency (median and worst case), cost per run.

## Risks 
The actual negotiation process might not produce better itineraries than picking one, which would defeat the whole purpose of having a multi-agent tool. The multi-agent approach might not even beat the single agent approach in the first place. Traveler agents might also give in to the most assertive agent. The experiments that we will be running in the evaluation section should reveal whether these issues occur. Also, the pipeline might take longer than 5 minutes to run since each negotiation round requires several model calls. Limiting negotiation to three rounds and setting a time limit are meant to prevent this.