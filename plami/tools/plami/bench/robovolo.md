## viewpoint
The task is phrased from the robot's own viewpoint: left and right, in front and behind are relative to the robot, which faces the table. The
agentview camera looks at the table from over the robot's left shoulder, so its image is diagonal to the robot: the robot's left is toward the lower
left of that image and its right toward the upper right; farther from the robot is toward the upper left, and the robot itself appears at the lower right.

## plan_viewpoint
"Left", "right", "in front" and "behind" in the task are relative to the robot, which faces the table; the agentview camera looks from over the
robot's left shoulder, so the robot's left is toward the lower left of its image and its right toward the upper right, farther from the robot toward the
upper left, and the robot itself at the lower right. Before the first action, note how the scene starts (stack order, what is where): the task may
ask about it later. Everything the task does not ask to move should stay where it is.

## first_call
If the task names an object only indirectly (by a property, a negation, a count or general knowledge), first work out which object it means, then
name that object to the policy by how it looks, such as "the red can". Otherwise, if the whole task is a single action, pass it to the policy verbatim.

## retry
Succeeded: proceed by passing the next action to run_policy. Progressing: call run_policy again with the same instruction. Failed: retry once; if the
report says a joint is at its limit, stow the arm home before the retry, so the policy starts from the configuration it was trained from. [manual:If it
still fails, assume manual control to complete the action using the other tools, then hand the next action back to run_policy. Move the arm only when
you have assumed manual control, including stowing operations.][nomanual:If it still fails, try the action with another phrasing or split the task
differently; there is no manual control of the arm on this robot.]

## actions
picking up an object and placing it in a container, on the table or on another object, moving an object to the left or right of another, stacking or unstacking, or lining objects up

## verify
an object resting inside its container, a block resting flat on the table, a can standing upright on another, the gripper clear of what it placed

## completion
Each action's conditions are verified when it completes, as described under Working the task, and need no second look. When the last action's effect
is verified, release, withdraw the hand, and take one observation to confirm that nothing was disturbed and the gripper is clear of what it placed; if something the task's result depends on was moved, put it back before you finish.

## grading
The grade is the benchmark's own success check for the task, evaluated during the episode: the task counts as done the first time its conditions hold.
Check the relevant conditions against the following evaluation rules.
Placement: an object placed in a container counts when its centre lies inside the container's opening, within about a centimetre, and the gripper no
longer touches it; placed on the table or on another object, when it rests on that surface with its centre over it, settled, not held. Relations:
to the left of, to the right of, in front of or behind another object means within a 45-degree cone in that direction from the object, in the
robot's own frame; next to means within a short distance of it. Stacks: an object counts as on top of another only when it rests on it, supported,
with its centre over it; a tower taken apart counts only when every piece rests on the table. Lines: objects in a line must share one axis within a
few centimetres and keep a gap between them. Counts: when the task names a number, or says all, every, only or none, exactly that many must satisfy
the condition, and the rest must not. In every case the gripper must have let go: an object still in the gripper is not placed.

## task_grading
The benchmark checks the task's conditions during the episode. When you believe the task is complete, call end_episode. That call is final: there is no second attempt, and you get no feedback before it, so check the scene yourself first. Fumbling is not failing: you may retry the task as often as you like within the turn and time budget. What you cannot retry is the declaration.
