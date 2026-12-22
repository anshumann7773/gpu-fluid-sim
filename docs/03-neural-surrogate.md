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

`surrogate/make_dataset.cpp` runs the C++ solver for random ellipses and rectangles with random size, angle, position and Reynolds number (20 to 150). Each simulation runs 24,000 steps to settle, then averages over 16,000 steps on a 256 × 64 grid.

| Set | Simulations | Used for |
|---|---|---|
| Training | 1,400 | learning |
| Validation | 200 | watching progress during training |
| Test | 200 | the final numbers, used once |
| Unseen shapes | 200 triangles | does it work beyond what it was shown? |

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

| Median error | Surrogate | Copying the most similar training flow |
|---|---|---|
| Known kinds of shapes, new examples | 6.7% | 33.6% |
| Triangles, never seen | 43% | 64% |

**Known shapes:** the network is five times better than copying, so it has learned something about the flow and not just memorised examples.

**Triangles:** it fails, and the picture in the README shows how. The wake bends to one side, and the network draws it almost straight. A likely reason, which we have not tested: ellipses and rectangles look the same when you turn them by 180°, so for them the tilt alone tells which way the wake bends. The network can learn that rule, but it does not work for triangles. Size does not explain it: large triangles have an error of 41%, small ones 50%.

This is the most useful result of the whole stage. A network is good at cases like those it was trained on, and gives no warning when it leaves them.

**Speed on 4 CPU threads:** the solver needs 665 ms per flow. The network needs 8 ms, plus 31 ms to compute the distance image. So the real speed-up is 17×, not the 81× we would get by leaving out the preparation. That step is a simple NumPy loop and could be made much faster.

**Speed on a Tesla T4:** the network needs 0.9 ms per flow in batches of 64, or 4 ms for a single flow. Preparing the input still runs on the CPU and takes 52 ms there. Our CUDA solver, at its best measured speed, would need about 115 ms per flow. So the honest speed-up is about 2×, not the 126× of the network alone. To gain more, the distance image would have to be computed on the GPU.

**Cost:** about 18 minutes for the training and validation simulations and 21 minutes of training.

## Check yourself

1. Why do we predict the average flow and not the flow at one moment?
2. What does the network see at the lowest resolution that it cannot see at full size?
3. What are skip connections for?
4. Why is the distance to the obstacle a better input than a 0/1 mask alone?
5. Why must `uy` change sign when we mirror the flow?
6. Why do we need a validation set and a separate test set?
7. The error on triangles is a different test than the error on ellipses. What does it tell you?
8. When would you not trust this network? (Think about Reynolds number, size, and two obstacles.)
9. After how many predictions has the surrogate saved more time than its data and training cost?
10. How would you change the training data so that triangles work? How would you prove that it helped?
