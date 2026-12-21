# Dynamic Vehicle Routing with Graph RL and Uncertainty Estimation

This file describes the project idea and the assignment requirements. The implementation plan is still being discussed and will be given separately. Do not start building until then.

## 1. Assignment overview

This is an undergraduate research project that combines Graph Neural Networks (GNNs) with Reinforcement Learning (RL). The assignment offers nine projects and each student or team chooses exactly one. This is the one I chose.

The work is to study the problem, implement a working solution, evaluate it experimentally and communicate the results clearly.

The objective is not merely to connect a GNN to an RL algorithm. A strong submission should define a meaningful graph representation and sequential decision problem, establish fair baselines, conduct controlled experiments, and explain what the results demonstrate.

### Learning outcomes

- Represent a real-world or optimization problem as a graph (nodes, edges, attributes, and graph changes).
- Define an RL environment using states/observations, actions, rewards, transitions, and termination conditions.
- Implement or adapt an appropriate GNN encoder and RL algorithm.
- Compare the proposed approach against meaningful non-GNN and/or non-RL baselines.
- Evaluate performance, robustness, computational cost, and limitations using reproducible experiments.
- Prepare technical documentation, source code, and an oral presentation.

### Selection rule

The selected project must be confirmed with the instructor before beginning implementation. The instructor may limit the number of teams assigned to the same topic.

## 2. The project

### Research problem

Plan routes for a fleet of vehicles when customer requests, travel conditions, or demand change over time. The system should respond to new information rather than solve only a fixed routing instance.

### Suggested GNN

GraphSAGE, GAT, or a temporal GNN to encode the road/customer graph, vehicle positions, demand, and time-dependent edge features.

### Suggested RL

PPO or an actor-critic method; optionally hierarchical RL for assigning customers to vehicles and selecting routes.

### State / observation

- Current graph
- Unserved customer requests
- Vehicle locations and capacities
- Time
- Estimated travel costs
- Uncertainty or demand estimates

### Action space

Select the next customer/stop, assign a request to a vehicle, or choose a routing decision. Use action masking to prevent infeasible choices.

### Reward design

Negative travel cost and lateness, with penalties for capacity violations, unserved requests, and excessive route length.

### Candidate public datasets and resources

- **VRP benchmark library:** benchmark instances for vehicle-routing variants.
- **NYC TLC trip record data:** real taxi trip records; students must construct a suitable road/demand graph and simulation.

### Evaluation measures

- Total distance/cost
- Average delay
- Service rate
- Vehicle utilization
- Runtime
- Performance under demand or travel-time perturbations

### Recommended scope

Start with a small static/dynamic VRP simulator. Add uncertainty estimation only after a reliable baseline is working.

### Important limitation

Real trip records are not a ready-made RL environment. Define a transparent simulator and avoid claiming that historical trip records alone prove live routing performance.
