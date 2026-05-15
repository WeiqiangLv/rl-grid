# Presentation Script: Modernizing RLGC with Gymnasium + PPO

Use this as speaker notes for `interview_deck_monochrome/template.html`.

## Slide 1 — Modernizing RLGC

Today I will walk through how I modernized one experiment from the RLGC project.

The original project uses reinforcement learning for power-grid emergency control. My goal was to keep the power-system simulator and IEEE 39-bus load-shedding task intact, but update the reinforcement-learning framework around it.

I upgraded the environment interface to Gymnasium, added a Stable-Baselines3 PPO training path, and ran it on the real Java/Py4J simulator rather than a mock environment.

## Slide 2 — The Ask

The task was partly technical and partly about transfer.

I had not previously worked deeply on power-grid projects, so the question was whether I could transfer my RL and simulation experience into this domain.

I interpreted the project as a boundary problem: the power-grid simulator is the domain engine, and the RL environment is the interface. If I could preserve the simulator semantics while modernizing that interface, then I could repeat the experiment with a newer RL stack.

## Slide 3 — Key Thesis

The main design decision was to avoid rewriting the power-grid logic.

Instead, I kept the InterPSS/RLGC Java simulator, the IEEE39 case files, the dynamic simulation configuration, and the load-shedding reward setup.

The upgraded part is the RL contract around the simulator: how reset and step work, how observations and actions are represented, and how the learning algorithm consumes the environment.

That kept the experiment recognizable while making it compatible with modern tooling.

## Slide 4 — Original vs Upgraded

The original README experiment uses the older OpenAI Gym API and OpenAI Baselines DQN for a discrete-action load-shedding setup.

The repository also has later SAC examples, but those use the old TensorFlow-era `stable_baselines` package.

For the upgraded path, I used Gymnasium and Stable-Baselines3. Gymnasium changes the environment contract: reset returns observation and info, and step returns observation, reward, terminated, truncated, and info.

I used the newest environment file, `PowerDynSimEnvDef_v8.py`, as the upgrade point, and added a new PPO training script rather than disturbing the older examples.

## Slide 5 — What Stayed Original

This slide is important because it shows I did not simplify away the domain.

The simulator is still the RLGC Java server running InterPSS, connected through Py4J.

The grid case is still the IEEE 39-bus system using the original RAW and DYR files.

The task is still emergency load shedding for voltage recovery, with actions scoped to Bus504, Bus507, and Bus518.

So the experiment remains a power-grid control problem. The modernization is in the RL framework and training workflow.

## Slide 6 — How PPO Uses the Environment

PPO sits outside the simulator.

At each step, Gymnasium receives observations from the Java simulator. These are voltage-history observations and action status values shaped into arrays for the policy.

PPO predicts a continuous action, which represents load shedding across the three action buses.

That action is passed through Py4J into InterPSS. The Java simulator advances the dynamic simulation and returns the next observation, reward, and termination status.

PPO then uses that experience to update the policy. This is the standard RL loop, but with the real grid simulator as the environment backend.

## Slide 7 — Implementation Detail

The code changes were intentionally concentrated.

In `PowerDynSimEnvDef_v8.py`, I replaced the old Gym imports with Gymnasium, updated `reset()` to accept seed and options, and updated `step()` to return the new five-value tuple.

I also made observations and continuous action spaces use `float32`, because current Stable-Baselines3 workflows expect that dtype.

Then I added `close()` so SB3 wrappers can shut down the Java gateway cleanly.

The new training script creates separate train and evaluation environments, wraps them with `Monitor`, trains PPO, saves checkpoints, and writes logs.

## Slide 8 — PPO Configuration

For the first run, I chose a conservative PPO baseline.

The policy is an MLP with two hidden layers of size 256. I used `n_steps=256`, `batch_size=64`, learning rate `3e-4`, and seed 19.

I ran it on CPU because this is an MLP policy and the simulator interaction is the main cost. For this use case, GPU acceleration is not necessarily the bottleneck.

The run shown here is 5,000 timesteps. That is a validation budget, not a final scientific training budget.

## Slide 9 — Real Run Results

This slide shows the evaluation checkpoints from the 5,000-step run.

The best evaluation checkpoint occurred at 4,000 timesteps, with mean reward around negative 4,382. The final 5,000-step checkpoint was worse, around negative 8,475, which is not surprising for a short and noisy RL run.

The important result is that the upgraded environment trained end to end: PPO interacted with the Java simulator, produced checkpoints, ran evaluation episodes, and saved the model.

I would not claim convergence from this short run. For a real comparison with the original paper results, the next step is a much longer run, such as 500,000 timesteps, ideally with multiple seeds.

## Slide 10 — What Was Produced

The upgrade produced both code and reproducible artifacts.

The final model is saved under the Gymnasium PPO run folder. There is also a best callback model, monitor logs, TensorBoard events, and NumPy evaluation reward output.

I also wrote two documentation files: one explaining the migration and one summarizing the run results.

That means the work is not just a code change. It is a repeatable experiment path that someone else can inspect, rerun, and extend.

## Slide 11 — Closing

The main takeaway is that I treated the power-grid simulator as the source of truth and modernized the RL boundary around it.

That let me transfer RL and simulation experience into a new domain without pretending to be a power-systems expert overnight.

I preserved the original domain setup, upgraded the environment API, applied a modern PPO baseline, and verified the full loop on the real machine.

For next steps, I would run a longer training budget, compare against the original DQN or SAC baselines, add seed sweeps, and prepare plots showing reward curves and policy behavior across fault scenarios.

## Short Closing Line

In short, this project shows that I can enter a new simulation-heavy domain, find the right abstraction boundary, modernize the RL stack, and validate the result with a real experiment.
