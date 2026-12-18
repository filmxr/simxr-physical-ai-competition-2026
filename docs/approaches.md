# Six approaches to robot manipulation in the Physical AI Competition

Sim XR scored 10.8 percentage points above OPG overall, yet OPG scored 2.9 points higher in MolmoSpaces. The difference came from RoboLab, where Sim XR scored 89.8% against OPG’s 65.2%. Both teams combined learned policies with specialist controllers. They differed in what the robot did after recognizing a familiar scene. OPG used visual and joint feedback to track a recorded demonstration. Some Sim XR controllers, including the mug specialist, estimated object pose and adjusted the approach directly.

This comparison covers six public write-ups available on 18 December 2026 at 14:00 UTC. The rankings and percentages below follow the public simulation board. The competition evaluates unseen tasks and real-robot performance separately.

[Two-page PDF](approaches.pdf) · [Official entries](https://competition.phail.ai/#writeups) · [Simulation board](https://competition.phail.ai/#leaderboard)

| Rank | Team | Total | MolmoSpaces | RoboLab |
| ---: | --- | ---: | ---: | ---: |
| 1 | [Sim XR](index.md) | 86.8% | 83.8% | 89.8% |
| 2 | [OPG](https://github.com/orocapangyo/phail2026/blob/c5d948b7f9aa3d7279c66608e5ecf1d91c967bca/reproducibility/N25H/WRITEUP.md) | 76.0% | 86.7% | 65.2% |
| 4 | [Chans](https://kcsgoodboy.github.io/projects/phail-two-policies/) | 65.0% | 65.7% | 64.3% |
| 8 | [Joki](https://wookkim1031.github.io/physical-ai-competition/) | 62.1% | 63.8% | 60.5% |
| 10 | [jlamperez](https://jlamperez.github.io/phail-2026/) | 60.7% | 58.1% | 63.3% |
| 17 | [Null Space](https://adithya.de/blog/how-far-a-robot-policy-gets-without-fine-tuning/) | 53.3% | 49.5% | 57.1% |

## Two ways to reuse a successful demonstration

**OPG** fitted a feedback controller to each demonstration. The robot matched the instruction, initial joint positions and camera views, then searched nearby steps in the recorded sequence and corrected joint errors. Its two controller libraries covered 128 of 210 tasks. The final revision gained 17 raw points across 28 targeted tasks and lost 7.0417 across the remaining 182. Each policy ran once per task on a familiar suite. The comparison leaves open how often a suitable demonstration would exist for a new task.

**Sim XR** kept some of the Python controllers we originally wrote to generate training data. Our red mug controller, written with Astra during development, estimated orientation from the base and handle, adjusted its approach and monitored the grasp. FLUX.3 Action handled unmatched scenes and could take over after a stall. With the same underlying FLUX checkpoint, the score rose from 122.37 to 182.25 points out of 210. Controller coverage, routing and timing changed together, so we cannot assign the gain to any one component.

### How far did the mug controller generalize?

In our original local comparison, the teaching controller stood the mug upright on **16 of 20** held-out starts. Its fine-tuned student succeeded on **2 of the same 20**.

In a separate local simulation study after submissions closed, we tested the teacher alone on a 5 × 5 grid of horizontal offsets from −20 to +20 mm in 10 mm steps along each axis. We repeated the grid at three yaw angles.

| Mug yaw | Successful starts |
| ---: | ---: |
| −18° | 19/25 |
| 0° | 16/25 |
| +18° | 11/25 |
| **Total** | **46/75** |

Each configuration ran once. The eight-success gap between the two extreme angles suggests a directional sensitivity worth investigating. The grid used different starts from the original experiment. We have no student result on this grid.

The [OPG report](https://github.com/orocapangyo/phail2026/blob/c5d948b7f9aa3d7279c66608e5ecf1d91c967bca/reproducibility/N25H/WRITEUP.md) gives a reason to repeat these starts. In two runs, the first 727 targets and their relative timing matched, yet a bottle rose by 20.57 cm in one and 3.04 cm in the other. The cause remains open.

## Four approaches to learned control

**Chans** paused MolmoBot to plan pick-and-place movements and kept it moving continuously for furniture tasks. Chans reported 98% correct camera ordering in simulation but missed all five initial hardware episodes with the color classifier. The team switched to edge features. For RoboLab and the real arm, Chans mixed 75% PolaRiS with 25% stock π₀.₅ weights. The mixture averaged 80.5 successes in 240 local episodes against 59.2 and 46.7 for its parents. Two mixture runs also changed serving settings. An earlier build with the same real-arm control path in a rehearsal achieved 7/10, with one borderline judgment and no matched stock-policy comparison.

**Joki** routed episodes by camera resolution and trained both specialists on scripted demonstrations. MolmoBot handled house scenes. FLUX received LoRA adapters trained on the same one-step computation used at inference. The routed system averaged 53.9% across three runs with stock FLUX and scored 62.1% once with tuned FLUX. Training covered replicas of 11 RoboLab tasks, leaving transfer to unfamiliar scenes uncertain. In a separate post-deadline test, additional training with photorealistic renders reduced the MolmoSpaces score by 9.5 percentage points. The effect on hardware was unknown.

**jlamperez** used one FLUX policy across environments and held the existing motion plan through inference delays before blending in new predictions. The final training mixture contained 23,415 episodes. On the real Franka, the earlier checkpoint achieved 8/16 and the final one 3/14. Nonbinary gripper targets in 300 real recordings could explain weaker closing commands. Training duration also changed, and the proposed correction remains untested.

**Null Space** routed by instruction wording, kept both pretrained policies fixed and requested new actions four steps early. Ten runs of the final image averaged 49.9%, with 53.3% the highest. The same image completed 14 of 21 real-arm episodes without a safety stop. The small sample and different task selection preclude a direct comparison with Chans or jlamperez.

## Three hypotheses for a matched evaluation

These are predictions from Sim XR. The hardware figures above come from team trials. Only a common evaluation could establish a ranking.

**Novel tasks.** We expect the advantage of specialist libraries to shrink on unseen task families. We would favor an early fallback to a general policy when the initial scene match is weak. Compare it with controller-only and model-only runs on identical starts. Freeze all entries before revealing the tasks and measure success, specialist selection and fallback frequency.

**Perturbed familiar tasks.** We expect controllers that estimate the current object pose to retain more successes than demonstration tracking as object poses change. Test both on identical translation and rotation grids, then vary camera pose and lighting independently.

**Real Franka.** For a binary close command, we expect training on the intended command instead of observed finger position to improve grasp retention on hardware. First validate camera ordering on the physical setup and measure its effect separately. Train paired FLUX checkpoints differing only in target encoding and measure successful grasps, completed tasks and safety stops.

For each comparison, match starting conditions, compute budgets and time limits. Randomize execution order, repeat trials and publish paired gains, losses and uncertainty intervals. Report each experiment separately.

## Acknowledgements

Positronic Robotics provided the competition evaluation platform, robot observations and public replays. Nebius and Positronic Robotics organized the competition. The robot evaluations in this work ran on the Positronic Robotics platform (https://positronic.ro).