**User Story:**

Will the trip make it out of the group chat? Many friend groups struggle to plan a trip without procrastinating, arguing, and giving up. We want to build a tool that’ll save time and headache in the planning process by producing the ideal itinerary. 

**Design:**

We designed three modes within our app: demo groups, custom groups, and trip room. The demo and custom groups serve as examples for testing, while the trip room is built for actual friend groups.

How the trip room works:
- A user creates a trip room, which generates a link that can be shared. This user becomes the host. The room can hold 2-5 users, including the host. 
- We ask each user to share travel dates and budget as well as preferences for location, accommodations, and activities. 
- A model (Gemini 3.5 Flash-Lite) turns these descriptions into a structured form that users can edit and submit to the room. This form includes budget (private by default), start and end dates, wants, specific wishes, won’t dos (private by default), won’t go tos (private by default), lodging tiers, and other preferences. If the budget or dates are missing, the model will prompt the user to add them before submitting. The user can also mark more fields as private.
- Once all users submit their forms, the host can start the negotiation process, which is traced in Langfuse.
- This process involves a catalog of 8 destinations and multiple agents, including a mediator agent and a traveler agent representing each user. Each destination has multiple lodging and activity options and their prices. 
- This process lasts at most three rounds or 150 seconds. It also ends early if there’s no improvement in the outcome.
- Before the first round, the code rules out destinations that don’t meet the hard constraints within each form: budget, dates, won’t dos, won’t go tos, and lodging tier.
- If none remain, the process ends and the code names the responsible constraint.
- In the first round, the mediator (Gemini 3.5 Flash) uses the feasible destinations to propose 2-3 itineraries. It cannot see any fields marked as private.
- The code checks each itinerary against the same hard constraints.
- Each traveler agent gives a 0-10 score for each itinerary that passes and notes any objections and compromises they would accept.
- The traveler agents reach agreement when 1) each gives a score of 6 or higher to an itinerary and 2) the process has at least two rounds. 
- Otherwise, the mediator uses the scores, objections, reasons for disagreement, and the best itinerary in another round. 
- After three rounds or 150 seconds, the code picks the itinerary with the highest minimum score from any round. If no round produced a feasible itinerary, the code builds one.
- The final output is an itinerary, its scores, and any compromises made.

**Evaluation:**

We created 30 synthetic groups of 2-5 fake travelers each. The agents only see written descriptions, but those fake travelers have set scores for preferences that the agents cannot see. An optimal itinerary is calculated from the fake travelers’ hidden preferences. After itineraries are produced, code deterministically calculates how satisfied each fake traveler is. The calculation is 20% based on the destination, 20% lodging, and 60% activities.

To determine how well the agent does at picking a satisfactory itinerary, we focused on the fake traveler that is the least satisfied with the chosen itinerary. We then compared how satisfied they were to how satisfied they would’ve been with a randomly selected valid itinerary and the optimal itinerary. For each group, this score is scaled so the random plan is 0 and the optimal plan is 1. Across all groups, those scores averaged about 0.47 and 0.56. If this normalized score is at least 0.5, and hard constraints are met, the run passes. Each group is run three times, and if all three runs pass, the group passes^3.

We ran two experiments. One included a fake traveler’s agent prompted to be pushy, to see if that increased the chances of that traveler’s preferences being favored. The other compared our setup against a single agent.

Results: Item, gap closed, pass^3, cost/run
* Random valid plan, 0, -, -
* Single Agent, 0.3, 5/30, $0.014
* Multi-agent, 0.33-0.38, 5-6/30, $0.03
* Optimal, 1, -, -

- Privacy upheld, hard constraints weren’t broken
- Multi-agent performed marginally better than single-agent, but didn’t involve one agent that had everyone's private data.
- A pushy agent didn’t help its traveler or hurt the group

**Token Cost:**

Source: Langfuse

Setup: Intake, 1 call per user
Each round:
- Mediator, 1 call
- Travelers, 1 call each in parallel

Run, Model calls, Time, Tokens, Cost
* Impossible, 0, <1s, 0, $0
* Conflict (4 travelers), 6-15, 9-67s, 14-41k, $0.03-0.12
* 30 eval groups, n/a, ~13s, ~18k, ~$0.03

Requiring a minimum of 2 rounds nearly doubles the cost but yields better results. The mediator accounts for 80-90% of the cost due to reasoning tokens that don’t appear in the output. Adjusting its reasoning effort to fit each task cut cost by 23%. 

**Metrics:**

Numeric:
- General: cost, latency, negotiation rounds, deadlock rate, least satisfied traveler improvement
- Share of groups: pass@1, pass^k
- Correlation: self-score vs. true satisfaction
- Lexical check: privacy leaks

**Risk:**

The negotiators would be too agreeable with one another due to their people-pleasing behaviors.
- We made it so that negotiation had to last at least 2 rounds, since in our previous design, each run finished in 1.24 rounds on average. While in the end, the agents were still agreeable, the fix allowed us to work around the issue instead of directly solving it, which we didn’t know how to.

A multi-agent approach wouldn’t perform better than single-agent.
- The multi-agent approach performed slightly better. The real advantage is privacy, and we deemed this as a necessary tradeoff, since multi-agent requires more resources.
