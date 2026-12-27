OpenAI launched GPT-6.3 Astra with a tennis demo: one camera, and the model rebuilds the ball's flight in 3D. 627k views.

It didn't publish an accuracy number, a cost or a runtime.

So I rebuilt the same task with classical computer vision and some 1800s physics, and measured it.

How it works:
1. Use the court lines to calibrate the camera (0.46 px error).
2. Track the ball in 2D (found in 91% of frames).
3. Fit a real ball flight to each shot (gravity, air drag, spin, bounce). Gravity sets the scale in metres.

On 30 simulated rallies where the true 3D path is known exactly:

• Physics fit: median error 6.7 cm, 151 of 153 in/out calls right
• Physics fit started from a small neural net: 6.4 cm, 152/153, all 7 close calls right, 2.3 s per rally on a CPU
• Neural net alone: 12 cm, 0 of 7 close calls
• Off-the-shelf depth AI (Depth Pro, Depth Anything V2): 6.4 m. Metres, not centimetres. At the ball's pixel it mostly sees the court behind the ball.

Then I ran it on OpenAI's own clip:
• 26 s of video in 46 s on a CPU, at no cost
• 16 shots, each fitted to within 1.8–4.0 px of the ball's position in the frame
• Same bounces as Astra's published overhead view, to a median of 36 cm, except one: the closest call. Astra's view says OUT by about 10 cm. Physics says IN by a few cm.

What Astra actually published: OpenAI's page doesn't hold a 3D path. It holds a 2D ball track and the hit and bounce times, and a short formula in the browser turns them into 3D. It assumes the ball is 1 m high at every hit and on the ground at every bounce, and fills in the depth in straight lines between them. There's no gravity in it.

What I couldn't do:
• The clip is AI-generated, so there's no ground truth for it.
• On that clip only our bounces are solid. Most of our shots start metres away from the player, so the path jumps between shots.
• I picked the hit times by hand and checked them frame by frame. My four attempts to find them automatically failed.
• The neural net didn't transfer to the real clip.

This isn't a claim that general models are useless. They're great for open-ended questions. But when the problem has known physics and a known geometry, about 2,000 lines of classical CV and physics go a long way: cheap, fast, explainable. And you can measure it.

Use the right tool for the job.

Code, benchmark and method: https://github.com/Silicon-Melter/tennis3d
Full write-up: https://noppawit-earth.github.io/projects/tennis3d/

#ComputerVision #MachineLearning #SportsAnalytics #OpenSource
