# The neural surrogate

## The idea

The solver needs tens of thousands of time steps before it can tell you the average flow around an obstacle. If you want to try 1,000 obstacle shapes, that adds up. A **surrogate** learns from finished simulations and then gives an approximate answer in one step.

It does not replace the solver. It gives a quick estimate, and the solver checks the interesting cases.

## What it learns

| Input (4 images) | Output (3 images) |
|---|---|
| where the obstacle is | average speed along the flow, `ux` |
| distance to the obstacle | average speed across the flow, `uy` |
| Reynolds number | how strongly the flow fluctuates |
| position along the channel | |

We predict the **average** flow, not one moment. A single moment depends on where the vortices happen to be, and that is not decided by the shape alone. The average is, so there is one correct answer to learn.

## The training data

`surrogate/make_dataset.cpp` runs the C++ solver for random obstacles: ellipses, rectangles, and irregular polygons with 4 to 7 corners. Size, angle, position and Reynolds number (20 to 150) are random too. Each simulation runs 24,000 steps to settle, then averages over 16,000 steps on a 256 × 64 grid.

| Set | Simulations | Used for |
|---|---|---|
| Training | 1,400 ellipses and rectangles, 1,400 polygons | learning |
| Validation | 200 of each | watching progress during training |
| Test | 200 of each | the final numbers |
| Triangles | 200 | does it work on a kind of shape it was never shown? |

**Free extra data:** the simulation wraps around from top to bottom, so shifting a flow up or down gives another correct flow. Mirroring it does too, if the sign of `uy` is flipped. Each training step uses a random shift and mirror.

## The network

A **U-Net** with about 920,000 weights (`surrogate/model.py`). It has two halves:

- **Going down:** the image is halved four times. Each cell of the small image sees a large area, which it needs because an obstacle affects the flow far behind it.
- **Going up:** the image grows back to full size. **Skip connections** bring back the fine details from the way down.

Two things are built in and don't need to be learned:

- The convolutions wrap around vertically, as the simulation does.
- Inside the obstacle the output is always exactly zero velocity.

## How we measure the error

```
error = size of (predicted − simulated) ÷ size of the simulated disturbance
```

The *disturbance* is what the obstacle changes: `ux − 1` and `uy`. We could also divide by the full speed. That would give a smaller, nicer number, because most of the flow simply moves at the inlet speed and is easy to predict. It would also hide the mistakes that matter.

We compare with a **baseline without learning**: take the most similar training case and copy its flow. If the network were not clearly better than that, it would have learned nothing useful.

## How we measure the speed

It is easy to get an impressive speed-up by comparing a network on a GPU with a slow solver on a CPU. McGreivy and Hakim [found this problem](https://arxiv.org/abs/2407.07218) in most papers they checked on machine learning for fluid equations. So we use the same machine for both, and the optimised C++ solver, not the NumPy one.

Two more things to be honest about:

- The training simulations and the training itself cost time too. A surrogate pays off only if you need many answers.
- The solver's accuracy can be raised by using a finer grid. The surrogate stays as good as its training data.

## What we measured

| Median error, new flows | Surrogate | Copying the most similar training flow |
|---|---|---|
| Ellipses and rectangles | 4.9% | 34% |
| Irregular polygons | 6.2% | 47% |
| Triangles, never trained on | 12% | 60% |

The network is far better than copying, so it has learned something about the flow and not just memorised examples. Triangles are still twice as hard as the shapes it knows.

## The triangle problem

Our first version was trained on ellipses and rectangles only. It looked good, until we tested it on triangles:

| Median error | Trained on ellipses and rectangles (1,400) | Plus irregular polygons (2,800) |
|---|---|---|
| Ellipses and rectangles | 6.7% | 4.9% |
| Triangles | **43%** | **12%** |

**What went wrong:** the wake of a triangle often bends to one side, and the network drew it almost straight. The size of the triangle hardly mattered.

**Our guess:** ellipses and rectangles look the same when you turn them by 180°. So for them, the tilt alone tells which way the wake bends. The network could learn that shortcut, and it does not work for triangles.

**The test:** add shapes without any symmetry to the training data, but no triangles. If the guess is right, the network can no longer use the shortcut and should do better on triangles too. It did, by a factor of 3.6.

**What this does not prove:** the second version also had twice as many training examples and trained twice as long. Some of the gain may come from that. A cleaner experiment would keep the number of examples the same.

The lesson: a good error on familiar cases says little about unfamiliar ones, and the network gives no warning. Always test on something it has never seen.

## The speed

**On 4 CPU threads** the solver needs 671 ms per flow and the surrogate 9 ms, from the obstacle to the finished flow. That is about 75× faster.

In our first version it was only 17×. The network was just as fast, but computing the distance image took 31 ms, four times as long as the network itself. It compared every cell with every solid cell. The new version uses Pythagoras to split the search: first the nearest solid cell within each row, then the best row. The result is the same (`tests/check_surrogate_inputs.py`), and it runs on the GPU too.

**On a Tesla T4**, input preparation included:

| | Time per flow |
|---|---|
| CUDA solver at its best measured speed (calculated) | 105 ms |
| Surrogate, one flow at a time | 6.2 ms (17× faster) |
| Surrogate, 64 flows at a time | 0.87 ms (120× faster) |

Give both numbers, not only the 120×. A single flow does not fill the GPU, so most of it sits idle. The first version took about 53 ms per flow here, nearly all of it for preparing the input on the CPU.

The solver's time is calculated: 16,384 cells × 40,000 steps ÷ 6,267 MLUPS. That speed is the best we measured, on a slightly larger grid, so the real solver would probably be slower.

**The cost:** about 35 minutes for the training and validation simulations and 42 minutes of training.

## Check yourself

1. Why do we predict the average flow and not the flow at one moment?
2. What does the network see at the lowest resolution that it cannot see at full size?
3. What are skip connections for?
4. Why is the distance to the obstacle a better input than a 0/1 mask alone?
5. Why must `uy` change sign when we mirror the flow?
6. Why do we need a validation set and a separate test set?
7. Why were triangles so hard for the first version? What did we change, and what did we expect to happen?
8. Why does that experiment not fully prove the guess? How would you design a cleaner one?
9. When would you not trust this network? (Think about Reynolds number, size, and two obstacles.)
10. After how many predictions has the surrogate saved more time than its data and training cost?
11. The network was fast, but the program was slow. How would you have found the reason?
