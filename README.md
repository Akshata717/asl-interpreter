# ASL Interpreter
 
A real-time American Sign Language **fingerspelling** recognizer that runs on a webcam and spells out words as you sign them. It uses MediaPipe hand landmarks and a Random Forest classifier, with a custom data-collection tool and a live speller interface.
 
<img width="400" height="295" alt="Screen Recording 2026-10-28 174628 (1)" src="https://github.com/user-attachments/assets/857d0df0-f67c-4587-a6ba-ed9189b9a31d" />
 
## Features
 
- **Real-time recognition** from a webcam using MediaPipe Hands (21 landmarks per hand)
- **Live word spelling:** one word per line, long words wrap every 16 letters, backspace pulls the previous word back for editing
- **Stable predictions:** a letter is only added when at least 80% of the last 15 frames agree
- **Custom data collection tool:** hold a letter to record about 10 samples per second, with live per-letter counts
- **Position- and scale-invariant features**, so signing closer, farther, or off-center doesn't change the result
- **Training pipeline** with data augmentation, a chronological train/test split, and a per-letter evaluation report
 
## How it works
 
```
webcam frame -> MediaPipe Hands -> 21 (x, y, z) landmarks -> normalize -> Random Forest -> letter
                                                                                    |
                                                    last 15 predictions -> 80% vote -> add letter to word
```
 
1. **Landmarks, not pixels.** MediaPipe extracts 21 hand landmarks. The classifier only sees 63 numbers per frame, so it's fast and mostly unaffected by background and lighting.
2. **Normalization.** The wrist becomes the origin and all coordinates are divided by the wrist-to-middle-knuckle distance. This removes hand position and camera distance from the features.
3. **Classifier.** A Random Forest (300 trees) trained on the normalized landmarks.
4. **Augmentation (training only).** Small rotations (±15°), size jitter (±10%), Gaussian noise, and mirrored copies to simulate the other hand.
5. **Voting.** Predictions are smoothed over a sliding window so a single misclassified frame doesn't add a wrong letter.
 
## Results
 
| Metric | Value |
|---|---|
| Test accuracy | **96.6%** |
| Macro F1 | 0.96 |
| Test samples | 1,912 |
| Classes | 26 (A-Z) |
 
**Evaluation method:** for each letter, the first 80% of recordings (in the order they were collected) are used for training and the last 20% for testing. Because samples are recorded in bursts, a random split would put near-duplicate frames in both sets and overstate accuracy, so the test set comes from later recordings.
 
**Strongest letters:** D, I, L, Q, X (F1 = 1.00).
**Weakest letters:** V (precision 0.74), H (recall 0.85), G (F1 0.91), K (recall 0.91).
 
 
## What I learned / development notes
 
- **Random splits inflate accuracy.** My first model scored 89% with a random split, but near-identical frames from the same recording burst were in both train and test. Switching to a chronological split gave a more honest number and exposed a real weakness: Q recall dropped to 0.09 because the later Q recordings looked different from the earlier ones. Re-recording Q with more variety fixed it.
- **Normalization helped before adding any data.** Removing hand position and distance from the features improved letters like A and G on a stricter test.
- **More data made some letters worse.** After recording a lot more data, R, U and V got worse. The cause was label noise: the recorder kept saving under the current letter while my hand was moving to the next sign. Deleting and re-recording those three letters in short, deliberate bursts brought them back up (R/U/V F1 went from about 0.70 to 0.84-0.98).
- **Clean data beat more data.**
 
## Getting started
 
**Requirements:** Python [3.x], a webcam, and the packages in `requirements.txt`.
 
```bash
git clone https://github.com/Akshata717/asl-interpreter.git
cd asl-interpreter
 
python -m venv venv
# Windows (PowerShell):
venv\Scripts\Activate.ps1
# macOS/Linux:
# source venv/bin/activate
 
pip install -r requirements.txt
```
 
### 1. Train the model
 
```bash
python train.py
```
 
This reads `dataset.csv`, prints the evaluation report, and saves `asl_model.pkl`.
 
### 2. Run the live speller
 
```bash
python predict.py
```
 
| Key | Action |
|---|---|
| Space | Finish the current word and start a new line |
| Backspace | Delete the last letter (or pull the previous word back) |
| `c` | Clear everything |
| `q` | Quit |
 
Hold a sign steadily for about a second for the letter to register.
 
### 3. (Optional) Collect your own data
 
```bash
python main.py
```
 
| Key | Action |
|---|---|
| A-Z | Start recording that letter (about 10 samples per second) |
| Space | Pause recording |
| Esc | Quit |
 
Tips for good data: move your hand slowly, vary the distance and angle, **pause with Space before changing your hand shape**, and record each letter in short bursts. After adding data, run `python train.py` again.
 
> Samples are saved as raw landmark coordinates (no images), and the same `normalize()` function must be used in both `train.py` and `predict.py`.
 
## Project structure
 
```
asl-interpreter/
|-- main.py           # data collection (writes dataset.csv)
|-- train.py          # normalization, augmentation, training, evaluation
|-- predict.py        # real-time speller
|-- dataset.csv       # recorded landmark samples ([N] rows)
|-- requirements.txt
`-- README.md
```
 
## Tech stack
 
Python, OpenCV, MediaPipe, scikit-learn, NumPy, pandas
 
## Possible next steps
 
- Evaluate on other signers (and report the cross-person accuracy)
- Add pairwise landmark-distance features to separate look-alike letters (R/U/V, fist letters)
- Compare against an SVM or small neural network
- Use sequences of frames to support J and Z
- Browser version with MediaPipe JS
 
## License
 
[Add a license, for example MIT]
 
