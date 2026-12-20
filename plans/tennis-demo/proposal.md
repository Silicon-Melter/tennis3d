WHAT WE WILL BUILD
A demo video maker: OpenAI's tennis clip on the left with our 3D result drawn back onto it, and our own 3D view
of the ball on the right, in sync. Below: an overhead court with every bounce (in green, out red) and a panel with
the current shot's speed, net clearance and call. The close call at 24.8 s plays in slow motion with a zoom and
"IN by 6.6 cm". Reads the clip and run_clip's results.json (astra-v7, hybrid H). Output 1920x1080 mp4 with the
clip's audio if ffmpeg is present. The clip and the video stay off the repository.

HOW WE WILL TEST IT
Hidden tests on a short rendered synthetic rally with known 3D truth: ball and bounce marks are drawn where the
camera projects them (within 2 px), shot speed, net clearance and in/out margins match truth, the left panel is the
source frame, and the output video has the right size and frame count (slow motion included).
The cmd step renders the Astra demo; the lead checks frames by eye before showing the owner.

WHY THIS TEST
A demo that draws the ball in the wrong place or prints wrong numbers would undercut the post; these are checked
against the simulator's truth.

COMPUTE
CPU only, minutes.
