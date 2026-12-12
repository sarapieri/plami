## viewpoint
For a simple, single-action task, the task is phrased from the robot's starting viewpoint: left and right are relative to it, and what the task refers
to is in view from there. In longer tasks, objects and places may be elsewhere in the scene.

## plan_viewpoint
A single-action task is phrased from the robot's initial viewpoint: "left" and "right" are relative to the robot, and referenced targets are within
its current view. In multi-step tasks, objects and locations may lie elsewhere in the scene.

## actions
picking and placing an object, opening or closing a door or drawer, turning a knob, pressing a button, toggling a faucet, or navigating to a location

## verify
a lid fully down on its jar, a mug touching the tray it stands on, a door or drawer at its end of travel, a handle or knob turned past its threshold

## simulator
The environment is a simulator and a running appliance may show no effect.

## grading
The grade is the benchmark's own success check for the task, evaluated during the episode: the task counts as done the first time its conditions hold.
Check the relevant conditions against the following evaluation rules.
Placement: an object placed in a container counts only if it rests on it near the container's centre, not on the rim; inside a fixture such as a
microwave, a sink or a cabinet, only when the whole object lies within the fixture's interior, nothing sticking out; on a surface, when it touches it;
next to or beside an object, when it is directly adjacent, within a hand's width, not merely on the same shelf. In every case the object counts as
placed only when it rests upright and settled where it was put, centred on its spot within a few centimetres, not leaning or wedged. Doors, drawers
and lids: anything that opens or closes counts as open only when fully open, and as closed only when fully shut, aligned or sealed. Appliances: a
burner or faucet counts as on when its knob or handle is turned clearly past off, about 20 degrees; an appliance with a button or dial counts by its
internal state, which only the button or dial changes, and in some appliances a further press turns it off again; buttons can be small, about 2 cm
wide, so confirm that the one pressed was the correct one; a timer dial must be set. Processes: washing, rinsing, stirring or scrubbing counts only
while it goes on for several seconds, with the water, utensil or sponge acting on the object; a single touch or pass does not. Completeness: when the
task says all objects, none may remain elsewhere, including inside closed fixtures such as cabinets and drawers. Clearance: most tasks also require
the hand to be at least 25 cm away from the object it handled, and 15 cm from a button.

## retry_nomanual
Succeeded: proceed by passing the next action to run_policy. Progressing: call run_policy again with the same instruction. Failed: retry up to twice.
If it still fails, there is no manual control of the arm in this setup, so end the episode.

## task_grading_privileged
The benchmark checks the task's conditions during the episode, and every tool result ends with that check. The episode ends by itself, with EPISODE
OVER, as soon as the check holds. Call end_episode only if you conclude the task cannot be completed; that call is final. Fumbling is not failing: you
may retry the task as often as you like within the turn and time budget.

## task_grading
The benchmark checks the task's conditions during the episode. When you believe the task is complete, call end_episode. That call is final: there is no second attempt, and you get no feedback before it, so check the scene yourself first. Fumbling is not failing: you may retry the task as often as you like within the turn and time budget. What you cannot retry is the declaration.
