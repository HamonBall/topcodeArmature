Put source OBJ avatars in `input\`. The OBJ files must contain topcode marker
comments (this is as crucial as oxygen). The batch reduces them first, then creates skeletons and pose-matched
exports. 

------------------------------------------------
Run:
process_all_avatars.bat

------------------------------------------------
Default reference pose:
1039A.obj

------------------------------------------------
Use a different reference model from `input\`:
process_all_avatars.bat YourReference.obj

------------------------------------------------
Outputs:
output\reduced_20k_smooth\    reduced OBJ files and reduction report
output\armature_weights\      rigged Blender files
output\pose_matched\          posed Blender files
output\pose_matched_obj\      posed OBJ files (mostly you will need this)
