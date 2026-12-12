# Kaggle Score Comparison

Two different ways to select best checkpoint:<br>
**A:** Highest Validation Accuracy<br>
**B:** Validation Accuracy with Validation Loss Control<br>

Two different ways to use training set:<br>
**1:** Fresh 80/20 training/validation split (33,600 / 8,400)<br>
**2:** Fresh training on all 42,000 labeled images (no validation set)<br>

**Results**<br>

| Entry | Data | AdamW decay | Epoch | Validation accuracy | Kaggle accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 | 80/20 split | 0.0001 | 9 | 99.4405% | **99.321%** |
| A2 | Full dataset | 0.0001 | 9 | Not applicable | 99.196% |
| B1 | 80/20 split | 0.001 | 2 | 99.3929% | 99.167% |
| B2 | Full dataset | 0.001 | 2 | Not applicable | 99.017% |

Notes:<br>
- A1 was verified at validation loss 0.104008 and 47 errors out of 8,400 at its highest-accuracy epoch
- B1 was verified at validation loss 0.041528 and 51 errors out of 8,400 at its minimum-loss epoch
- the epoch numbers match, however the full-data runs take about 25% more optimizer updates per epoch
- How A2 and B2 were chosen: A1 and B1 each trained for 10 epochs, then picked epochs 9 and 2 using validation. A2 and B2 reused those epoch counts as fixed stopping points. meaning,  with no validation. i couldn’t select a checkpoint based on validation. so i reused the same stopping points.. this has obvious flaws

**Config**<br>

All four use the Bespoke CNN with:
- ReLU,
- AdamW,
- learning rate 0.00075,
- batch size 64,
- seeds 42,
- data augmentation: 19 randomized image rotations within ±10°
- fixed 2,000-update warm-up

**Observations**<br>

We did better on Kaggle Accuracy when we used only 80% of the full training dataset.<br>
When we used the full training dataset, we actually performed worse.<br>
Some interesting ideas about how this could come about:<br>
- the two Notes listed above would/could have a significant impact: 25% more optimizer updates and how A2 and B2 were chosen
- with how I am performance sweeping for the best hyperparameter choices, I could see it not necessarily being the best hyperparameters given an expanded dataset
- It could be that with the full dataset, I could performance sweep in the same way, but without a validation set, that would only leave the Kaggle Accuracy for verification, thus defeating the purpose
