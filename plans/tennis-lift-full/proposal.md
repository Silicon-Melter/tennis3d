WHAT WE WILL BUILD
Nothing new. Train method C, the learned 3D model merged in PR #7, all the way through: 40,000 steps instead of
the 18,000 the last run reached before its time limit cut it off. Then score it against physics (method B) on the
same 30 unseen rallies as before (seed 11000), so the post compares physics with a fully trained model.

HOW WE WILL TEST IT
The code is already verified (swe-verify PASS @ 6f763de). This plan's checks are the training log (validation
error every 2,000 steps on 200 fixed rallies) and the final evaluation table, which must be comparable with the
step-18,000 result (C 0.337 m, B 0.066 m median 3D error).

WHY THIS TEST
A half-trained model would make the learned approach look worse than it is. The same evaluation seed lets us
compare directly with the earlier result.

COMPUTE
GPU 1 on the 3070, pinned with CUDA_VISIBLE_DEVICES=1 (the last run landed on GPU 0). The last run managed
1.5-2.4 steps/s because simulating rallies on the CPU is the bottleneck; each worker now runs with one thread
(OMP_NUM_THREADS=1) to stop 24 workers oversubscribing the 32 cores. Expected 4-6 hours; time limit 8 hours.
Evaluation runs on the CPU, about 10 minutes.
