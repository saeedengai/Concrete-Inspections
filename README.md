# Concrete Inspections

An experiment that uses Meta's image model SAM 2 to outline damage in photos of concrete. It was made for an industry project at George Brown College.

## The result

**The outlines are not accurate enough for real inspections yet.** On the test photos, the predicted and true damage areas overlap by 37%.

| Measure | Test score | Meaning |
| --- | --- | --- |
| IoU | 0.37 | Overlap between the predicted and true areas |
| Precision | 0.84 | Most of what it marks is really damage |
| Recall | 0.48 | It marks only about half of the damage |
| F1 | 0.48 | Precision and recall combined |

The model is cautious: what it marks is usually right, but it misses a lot.

## How it was done

1. Loaded 640 by 640 photos with labelled damage areas in COCO format.
2. Gave SAM 2 a hint for each photo: either up to three points or a box around the damage.
3. Compared its outline with the labelled area, using separate validation and test photos.
4. Tried changing the photos at random (augmentation). F1 did not improve (0.46 against 0.48), so it was not used.
5. Ran 10 rounds of training on 134 photos.

## Known problems

- **The training did not change the model.** The code turns each prediction into a plain NumPy array before measuring the error, so nothing flows back to the model. The training loss stayed flat (0.73 at the start, 0.76 at the end). The scores above therefore describe the original SAM 2 model.
- **Points and boxes were not compared fairly.** The type of hint is picked at random for each photo, even when the test asks for only one type.
- **The hints come from the correct answers.** Scores on new photos would probably be lower.
- The dataset is small.

## What to try next

- Train through the model directly instead of through `SAM2ImagePredictor`, so that it can learn.
- Fix the type of hint for each test, then compare points with boxes again.
- Add more labelled photos.

## Files

- [`SAM2 -Concrete Inspections.ipynb`](SAM2%20-Concrete%20Inspections.ipynb): the notebook, with its saved output.
- `SAM2_Concrete_Inspections`: the same work as a plain script.

The photos and the model file are not included, and the notebook uses file paths from the original computer.

## Credit

Built on [SAM 2](https://github.com/facebookresearch/sam2) by Meta AI.

Built by [Saeed Hosseinzadeh](https://github.com/saeedengai)
