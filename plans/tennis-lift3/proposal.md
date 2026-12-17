WHAT WE WILL BUILD
Method C, the "learned" answer. A small transformer network (about 1 million parameters) reads the 2D ball track,
the court lines in the image and the audio hit times, and outputs the ball's 3D position in every frame. It is
trained only on simulated rallies, generated on the fly with random camera positions and random tracker noise, as in
the published SynthNet and Kienzle et al. work. It gets exactly the inputs method B gets, and never the true camera.
Then it is trained for about 2 hours on the 3070's GPU 1 and scored against method B on 30 unseen rallies.

HOW WE WILL TEST IT
Hidden unit tests on CPU: the feature layout and normalisation, padding, a loss of exactly zero on the truth, a
reproducible data stream, a checkpoint that saves and loads to identical outputs, and that the network can memorise
a small batch. That is the standard proof that the model, loss and optimiser are wired correctly. The real result is
the evaluation table after training.

WHY THIS TEST
Learned models fail silently: a wrong sign in a normalisation still trains, just badly. Pinning the data and loss
to exact values, and proving the network can fit a small batch, separates "the idea does not work" from "the code is
wrong" before we spend GPU hours.

COMPUTE
The GPU environment (~/.venvs/tennis3d) is the one the tennis-depth plan sets up on the 3070; this plan only checks it.
Tests: CPU. Training: GPU 1 on the 3070, about 2 hours, so the board will hold it for the owner's Go. Then a short
evaluation (CPU/GPU, minutes).
