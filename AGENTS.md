# Repository instructions

## Standalone lessons

Every lesson practice and solution must be a standalone Python file. Include the full kernel source, launch code, required helpers, and default configurations in each file. Imports from the Python standard library and the project’s installed dependencies are fine.

Never import or dynamically load code from another lesson. A practice must also run independently of its matching solution and sibling helper files. When a lesson builds on an earlier one, copy the relevant implementation into the new lesson and make the change there. Keep the practice and solution in sync except for the exercise TODOs and their guards.

Verify independence by copying each file on its own outside the repository and running it in the project environment. Check the solution, the unfinished starter, and a temporarily completed practice.

## FlyDSL kernel naming

Follow [KERNEL_NAMING.md](KERNEL_NAMING.md) when writing or refactoring FlyDSL kernels. Name intermediate views, tile collections and register fragments by operand, memory space, ownership and representation. Use the same names in practices, solutions and walkthroughs.

## Configuration changes between lessons

When progressing from one lesson to the next, add at most one new configuration parameter. Count only parameters introduced in the new lesson. Before adding a second or subsequent parameter, explain what independent behavior it controls, why the existing parameters are insufficient, and obtain explicit permission from the user.

## Performance progression

Keep an optimization lesson in a performance progression only when it produces correct results and beats the preceding retained lesson on every declared benchmark case. Compare both on the same device and software environment, with identical inputs, routing, precision and timing boundaries. Time all work from the shared inputs through the final output, including preparation and reduction. Use repeated, interleaved measurements and record the results. A tie, regression or inconclusive measurement does not qualify. Tune and remeasure, or move the candidate out of the progression and compare the next candidate with the last retained lesson. Preserve unsuccessful measurements for review.
