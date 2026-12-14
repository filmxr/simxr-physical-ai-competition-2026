# When the teacher outperformed the student

## How Sim XR combined FLUX.3 Action with camera-based controllers in the Physical AI Competition

Georgy Molodtsov, Mikhail Kats and Mikhail Mokrushin · Sim XR · 14 December 2026  
Technical write-up · [Code and examples](../README.md)

[![Watch the Sim XR Physical AI Competition film on YouTube](video.jpg)](https://youtu.be/qfldn28fgSk)

[Watch on YouTube · 4 min 30 sec](https://youtu.be/qfldn28fgSk)

We asked Astra to write a Python controller that could stand a red mug upright. We wanted to generate demonstrations for a robot policy. When we tested both systems on the same 20 new starting poses in simulation, the fine-tuned policy succeeded twice. The controller that generated its training data succeeded 16 times.

We kept the controller. That left a harder question. When should the robot trust a specialist, and when should it give control back to the learned policy?

Our [final entry](https://competition.phail.ai/replay?board=competition.sim_stage_2_v5&submission=676bbeae44b93346) scored **182.25 out of 210 points (86.79%)** and ranked first on the [public simulation leaderboard](https://competition.phail.ai/#leaderboard) on December 14. The competition selects finalists on unseen tasks and awards the overall prizes based on real-robot performance. This account covers the public simulation round and our local experiments.

## One container for two simulators

In the [Nebius × Positronic Robotics Physical AI Competition](https://competition.phail.ai/rules), a simulated Franka arm received an instruction, two external camera views, a wrist view and robot state. The same offline container had to serve up to 12 concurrent sessions on a shared 24 GB GPU slice. MolmoSpaces and RoboLab each contributed 50 standard and 55 lab tasks. Partial credit counted.

Our team normally records human demonstrations in VR. We started with Positronic WebXR and our own Isaac Sim workflow. After fine-tuning GR00T on a small set of demonstrations, we saw local improvements on practiced tasks. Across the public set, full completions fell from 63 to 44. This was our first warning about using a narrow development set to select a general policy.

We measured 1.15 seconds per action chunk for a four-step build of [FLUX.3 Action](https://github.com/black-forest-labs/flux-action) and 0.33 seconds for a one-step build in local three-camera tests. We chose the faster build. In the competition the simulation clock keeps running during inference. On one cube task, the arm was still holding the cube when time expired. Batching commands let it release the cube in time.

The initial FLUX entry scored 44.68%. We collected 200 successful planner demonstrations in MolmoSpaces, including 142 picks and 58 pick-and-place sequences, and trained for 20,000 steps. Scores across submissions ranged from 54.48% to 58.27%. A separate run with 600 demonstrations at the same step budget scored 54.36%, just 0.12 percentage points below the lower end of that range. We could draw very little from the difference.

## A local replica can pass for the wrong reason

For 110 lab tasks we had instructions and replays but no ready-made local scenes. On November 27, we checked the public results of 49 teams and found a successful example for 95 tasks. Three views per example gave us 285 recordings. We used them as visual references and compared them with our own attempts. We excluded other teams’ trajectories from training.

For a pair of transparent boxes, we tracked the rims in two views, estimated the dimensions and rebuilt the setup in MuJoCo. Our controller passed both local layouts. In one run the upper box rose 25.051 mm against a local threshold of 25 mm. We had cleared our own test by 0.051 mm.

The competition awarded zero points. The images constrained the geometry. Friction, contact dynamics and the exact cause of the failure remained uncertain. We learned to record the margin above a local threshold alongside the binary verdict.

![Two camera views and the local box reconstruction](boxes.jpg)

## Three different ways to use the red mug

**Assisted correction.** We paused a local simulation after a missed grasp. With images and simulator pose information, Astra adjusted the wrist angle and grip timing. All three assisted recoveries worked. After training on those corrections, FLUX succeeded once in ten new starts, matching the original model’s count on a different start.

**Demonstration generation.** We used Astra during development to write a Python controller that worked from camera images and joint readings. It estimated mug orientation from the base and handle, adjusted the approach and monitored separation during the grasp. It succeeded on 30 of 40 training starts. The 30 successes yielded 10,041 transitions. We fine-tuned the 200-demonstration FLUX checkpoint on those recordings.

**Direct execution.** We evaluated the teaching controller alongside the learned policies. The task was to leave the red mug upright with its opening facing up. A lift alone was insufficient.

| Local method | Same 20 held-out starts | Additional 20 fresh starts |
| --- | ---: | ---: |
| Parent FLUX checkpoint | 1/20 | 2/20 |
| FLUX after 1,000 additional steps | 1/20 | — |
| FLUX after 2,000 additional steps | 2/20 | 0/20 |
| Camera-based Python controller | 16/20 | — |

A dash indicates an unreported comparison. The apparent one-success improvement disappeared on the fresh set. The controller result is specific to the first set and this task. We did not establish the cause of the weak transfer.

In a separate diagnostic with a 5,000-step checkpoint, we supplied recorded observations from one training example and executed the first 96 predicted actions from its initial pose. Wrist position diverged from the reference by 39.4 mm at step 12, well before the controller’s first contact at step 67. Inspecting the approach gave us a more specific debugging target than the final grasp outcome.

![Upright mug outcomes on the 20 matched starts](test.jpg)

## How we chose a controller

Our first router used camera images to choose between two FLUX variants. It recognized the simulator in 50 out of 50 new local MolmoSpaces scenes. The competition entry scored 47.46%, below an earlier single-model entry at 52.42%. Several things changed between the two runs. A correct scene classification alone gave us little evidence that the chosen policy would succeed.

We changed the decision to account for the requested action. In RoboLab, an inverted red mug might need to be stood upright. In a MolmoSpaces lab scene an upright red mug might need to move to the center of the table.

1. Normalize the instruction and look up candidate skills.
2. Check the camera views against the skill’s expected scene and camera order. For one studio check, we reduced each external image to 32 × 18 grayscale pixels and compared the top five and bottom four rows with reference signatures. This kept the test usable when the arm obscured the center.
3. Run a matching specialist with camera feedback. Let FLUX handle an unmatched scene or instruction.
4. Monitor execution. On a recoverable stall, let FLUX continue from the current state.

In MolmoSpaces Lab task 52 the gripper stopped descending toward a drawer. From request 84 onward, FLUX supplied the commands. The task earned a full point. All language-model assistance took place during development. The submitted system ran offline.

On 210 archived starts, we reconstructed 109 initial choices of a controller and 101 of FLUX. In a separate load test we ran 12 concurrent sessions over 576 calls, with a maximum observed latency of 4.32 seconds. These measurements describe initial routing and serving capacity respectively.

![Scene checks and handoff to FLUX](router.jpg)

## Where the score changed

We compared our [best fine-tuned FLUX entry](https://competition.phail.ai/replay?board=competition.sim_stage_2_v5&submission=3678d33678561) with [RC10](https://competition.phail.ai/replay?board=competition.sim_stage_2_v5&submission=676bbeae44b93346). Both used the same underlying FLUX checkpoint. The comparison includes changes in routing, controller coverage and timing.

| Public simulation subset | FLUX | RC10 | Available points |
| --- | ---: | ---: | ---: |
| MolmoSpaces standard | 23 | 46 | 50 |
| MolmoSpaces lab | 35 | 42 | 55 |
| RoboLab standard | 26.37 | 46.25 | 50 |
| RoboLab lab | 38 | 48 | 55 |
| **Total** | **122.37** | **182.25** | **210** |
| **Score** | **58.27%** | **86.79%** | **100%** |

Standard tasks accounted for 42.88 of the 59.88 additional points. We could reset those scenes locally and iterate on them. We cannot isolate the contribution of any one component from the two submissions.

Of the 180 tasks awarded full credit in RC10, we attribute 83 to controllers, 92 to FLUX and five to a handoff. This is our reconstruction from command logs. Positronic scored the tasks. The distinction matters because a skill that starts an episode may hand it off before completion.

The last revision also lost points. Relative to the immediately preceding entry, RC10 gained 12.50 points on some tasks and lost 8.25 on others. In one replay FLUX removed a pen from a glass. The same model scored zero on that task in the final run. Reporting only the net gain of 4.25 points would hide that regression.

![Public simulation points by subset](scores.jpg)

## What we would test next

The final entry stood the red mug upright in its public replay. We still need to learn how sensitive these skills are to changes in camera pose, object placement and physical contact. We had access to hardware evaluation credits and ran out of time to use them.

Our next experiment would pair human corrections in VR with controller demonstrations from matched starts. We would reserve fresh poses for testing, record the approach error and first contact, and evaluate the same policy on hardware early enough to use those observations in the next iteration.

## Reproduction status

The public replays above identify the evaluated entries. A reproduction of the mug comparison needs the exact controller revision used to generate the demonstrations, the parent checkpoint, both fine-tunes, the start sets and the upright-success check. The [rebuild guide](reproduction.md) covers the submitted controller stack and the 200-demonstration FLUX checkpoint.

We built RC10 from source using the standard Docker cache and tested it offline on one known episode. The policy completed candle episode 295 under `strict_v1` in 158 steps with zero arm refusals. We did not repeat the full evaluation that produced the 86.79% leaderboard score.

## Acknowledgements

Positronic Robotics provided the competition evaluation platform, robot observations and public replays. Nebius and Positronic Robotics organized the competition. The robot evaluations in this work ran on the Positronic Robotics platform (https://positronic.ro).
