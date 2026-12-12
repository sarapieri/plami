## tools
observe reads the cameras with depth and calibration, camera_views reads them without, camera_raw reads one at native
resolution; get_proprio reads the gripper pose, the fingers, the joints and the base; move_to moves the gripper to a world-frame pose, set_gripper
opens or closes it, navigate_to drives the base, stow_arm parks the arm; query_depth turns pixels of an image into world points and surfaces,
check_reach says whether a pose is within the arm's range; run_policy hands one atomic action to the learned policy and check_policy shows what it
did; end_episode ends the task. Each tool's description says what it takes and returns.

## plan
Execute the task as a sequence of atomic actions. An atomic action consists of applying one skill to one object or fixture[actions:, such as
{actions}] (refer to the run_policy description for examples).{viewpoint} Phrase each action using the exact words and names provided in the task
instruction. If the entire task is a single atomic action, pass the instruction to the policy verbatim. Pass each action to run_policy from the
robot's current location and let the execution complete. Once it finishes, keep the robot stationary and judge from the state, using the execution
report and check_policy (if visual verification is needed), after every call, including retries: the action's effect is there on the right object
(succeeded), the policy was still working towards it when the run stopped (progressing), or it is not there and the policy stopped or went wrong
(failed). "Still moving" at the step cap says nothing by itself. After check_policy, say in one sentence what the strip shows and your verdict before
the next call. Look at what actually happens in the strip, as it may differ from what you expect: check that the policy acted on the object or part
named in the instruction and that the result shows where it should. Never rerun an action whose effect is already there; if in doubt whether an action is complete, use other tools such as depth instead
of rerunning the policy, which may undo it. To verify a state, find a view where the part is visible, read its position with query_depth, and compare
it with an observation taken before the action, by its frame_id[verify:: {verify}]; judge against the evaluation rules under Finishing.[simulator:
{simulator}] Succeeded: proceed by passing the next action to run_policy. Progressing: call run_policy again with the same instruction. Failed: retry
up to twice; if the report says a joint is at its limit, stow the arm home before the retry, so the policy starts from the configuration it was
trained from. [manual:If it still fails, assume manual control to complete the action using the other tools, then hand the next action back to
run_policy. Move the arm or the base only when you have assumed manual control, including stowing operations.][nomanual:If it still fails, try the
action with another phrasing or split the task differently; there is no manual control of the arm on this robot.]

## task
Work through the task one action at a time[actions:; an action applies one skill to one object or fixture, such as {actions}].{viewpoint} To
verify a state, find a view where the part is visible, read its position with query_depth, and compare it with an observation taken before the
action, by its frame_id[verify:: {verify}]; judge against the evaluation rules under Finishing.[simulator: {simulator}]

## working
While in manual control, ensure every coordinate sent to move_to or navigate_to originates directly from a tool (such as a point from query_depth
or a pose from get_proprio); never estimate coordinates visually. Inspect feedback continuously and adjust as needed. Stow the arm clear whenever it
obstructs required visual feedback.

## images
In the depth images darker is nearer, black is invalid, not a near surface, and the grey scale is the same in every frame (0.05 to 3 m); for metric
values use query_depth. Each image comes with its camera calibration, in the world frame of get_proprio and move_to, and a frame_id: query_depth
reads them, so pass the frame_id of the image you are looking at.

## completion
Each action's conditions are verified when it completes, as described under Working the task, and need no second look. When the last action's effect
is verified, release, withdraw the hand, and take one observation to confirm that nothing was disturbed and the clearances hold.

## readout_on
the commanded open/closed state and the measured finger width, not grasp success.

## readout_off
and the commanded open/closed state, not measured jaw width or grasp success.

## calibration
with T_robot_from_camera (rotation and translation rows); each camera's intrinsics K are given above
