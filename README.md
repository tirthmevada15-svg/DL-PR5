# PR 5: Sentiment Analysis with RNN, LSTM and GRU

## Project overview
This project classifies IMDB movie reviews as positive or negative. It starts with text cleaning, tokenisation and padding, builds an order-blind ANN baseline, and then builds SimpleRNN, LSTM, Stacked LSTM and GRU models with TensorFlow / Keras. It also studies the vanishing and exploding gradient problems with experiments, and ends with a model comparison, an error analysis, an inference function and a recommendation.

## Objective
Binary sentiment classification (positive = 1, negative = 0) of raw movie reviews using a many-to-one recurrent network, and understanding WHY SimpleRNN, LSTM and GRU behave differently.

## Dataset
- Name: IMDB Dataset of 50K Movie Reviews (Kaggle)
- Link: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
- 50,000 reviews (25,000 positive and 25,000 negative); 418 exact duplicates are removed, leaving 49,582 reviews.
- Citation: Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y. and Potts, C. (2011). Learning Word Vectors for Sentiment Analysis. Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics (ACL 2011). Stanford AI Lab, Large Movie Review Dataset.
- The dataset is NOT included in this repository (to keep it small and respect the data licence).

How to get the dataset:
1. Download the dataset from the Kaggle link above (a Kaggle account is needed) and unzip it.
2. The file is a single CSV. Make sure it is named exactly `IMDB Dataset.csv` (with a space; some downloads use `IMDB_Dataset.csv`, in which case rename it).
3. Place it in the same folder as `DL_PR5.ipynb`.

The Keras built-in `keras.datasets.imdb` is NOT used.

## Technologies and libraries
Python 3, Jupyter Notebook, TensorFlow 2.x / Keras, scikit-learn, pandas, numpy, matplotlib, seaborn. The reported results were produced with TensorFlow 2.22.0 (CPU) and Keras 3.

## Project folder structure
```text
PR5_Sentiment_Analysis/
|-- DL_PR5.ipynb          (complete notebook with outputs)
|-- DL_PR5.html           (HTML export of the notebook)
|-- README.md
|-- requirements.txt
|-- plots/                (all figures, saved by the notebook)
|-- results/              (CSV result tables)
|-- models/               (trained models and tokenizer)
```
The `IMDB Dataset.csv` file has to be added by you (see above).

## Preprocessing summary
1. Load the CSV, check shape, class balance and missing values.
2. Remove 418 duplicate reviews BEFORE splitting (to avoid data leakage).
3. `clean_text`: lowercase, remove HTML tags, keep only letters and apostrophes, collapse spaces. Stop-words are kept because words like "not" change the sentiment.
4. Stratified 80/20 train/test split (`random_state=42`) BEFORE fitting the tokenizer.
5. `Tokenizer(num_words=10000, oov_token='<OOV>')` fitted on training texts only.
6. `pad_sequences` with `MAXLEN = 450` (the 90th percentile of review length rounded to 50), `padding='pre'` and `truncating='pre'`.

## The seven tasks
1. **Task 1:** Loading, duplicates, cleaning, length analysis (histogram and boxplot), split, tokenisation, padding and why text is sequential.
2. **Task 2:** Order-blind ANN baseline, RNN intuition and equation, manual NumPy forward pass with heatmap, verification against Keras with `np.allclose`, parameter formula and an RNN vs ANN table.
3. **Task 3:** The four types of RNN with output shapes, the SimpleRNN sentiment model (many-to-one), training curves, evaluation and the Embedding layer.
4. **Task 4:** Backpropagation through time, vanishing and exploding gradients, a per-time-step gradient norm plot, accuracy vs sequence length, exploding gradient demo with and without clipping, and a problems summary table.
5. **Task 5:** LSTM theory, parameter formula, manual NumPy LSTM steps, training and evaluation, gradient comparison with SimpleRNN and a Stacked LSTM.
6. **Task 6:** GRU theory, GRU vs LSTM table, parameter formula (`reset_after=True`), training and evaluation, a three-way gradient plot and a hidden-unit sensitivity study.
7. **Task 7:** Final results table, ROC curves, accuracy by review length, error analysis, `predict_sentiment()` and the recommendation.

## Models implemented
ANN baseline (Embedding, Flatten, Dense), SimpleRNN(64), LSTM(64), Stacked LSTM (LSTM(64) then LSTM(32)) and GRU(64). All use Embedding(10000, 32), a sigmoid output, Adam (lr = 0.001), binary cross-entropy, batch size 64, validation split 0.1 and EarlyStopping (patience 3, restore best weights), except the ANN baseline which is trained for a fixed 5 epochs as required.

## Evaluation metrics
Accuracy, Precision, Recall, F1-score, ROC-AUC, classification report and confusion matrix on the 9,917 test reviews.

## Results and model comparison
| Model | Parameters | Time per Epoch (s) | Epochs Trained | Test Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| ANN baseline | 1241729 | 9.4 | 5 | 0.8679 | 0.8596 | 0.8807 | 0.8700 | 0.9395 |
| SimpleRNN | 326273 | 39.6 | 8 | 0.8300 | 0.8338 | 0.8258 | 0.8298 | 0.8947 |
| LSTM | 344897 | 76.1 | 4 | 0.8792 | 0.8644 | 0.9005 | 0.8821 | 0.9483 |
| Stacked LSTM | 357281 | 133.0 | 4 | 0.8710 | 0.8381 | 0.9208 | 0.8775 | 0.9444 |
| GRU | 338881 | 79.8 | 5 | 0.8828 | 0.8537 | 0.9251 | 0.8879 | 0.9521 |

Hidden-unit sensitivity (6 epochs each, no early stopping):

| Cell | Units | Parameters | Test Accuracy |
|---|---|---|---|
| LSTM | 32 | 328353 | 0.8693 |
| LSTM | 64 | 344897 | 0.8719 |
| LSTM | 128 | 402561 | 0.8588 |
| GRU | 32 | 326369 | 0.8857 |
| GRU | 64 | 338881 | 0.8777 |
| GRU | 128 | 382337 | 0.8522 |

Accuracy of the best model (GRU) and the SimpleRNN by review length: short (below 100 words) 0.886 vs 0.849, medium (100 to 250 words) 0.889 vs 0.834, long (above 250 words) 0.870 vs 0.814.

Gradient-norm plot (`plots/gradient_norms_all_cells.png`): the average gradient norm of the loss with respect to the hidden state at every time step, measured on the trained models with one batch of 64 reviews (float64, log scale). The SimpleRNN gradient is about 1.4e-23 at time step 1 while the LSTM and GRU gradients are about 8.3e-06 and 2.3e-05, so gated cells keep much more gradient for the early words.

![Gradient norm per time step](plots/gradient_norms_all_cells.png)

Important notes about the results:
- Every number comes from a single training run per model with fixed seeds. The SimpleRNN gave different results in two separate full runs (the accuracy by sequence length experiment in Task 4.4), so small differences between models should not be over-interpreted.
- In the exploding gradient demo, Adam with lr = 0.05 and `clipnorm=1.0` produced NaN loss while SGD with lr = 1.0 improved with clipping. This is described in the notebook.
- Task 4.3 does not watch the output of `SimpleRNN(return_sequences=True)` directly, because that gives zero gradient for every step except the last. The notebook unrolls the recurrence with `SimpleRNNCell`, `LSTMCell` and `GRUCell` and measures the gradient with respect to each hidden state. This is explained in the notebook.
- The `input_length` argument of `Embedding` was removed in newer Keras versions, so `Input(shape=(MAXLEN,))` is used instead.

## Recommendation
Use the **GRU** (32 to 64 units) with EarlyStopping. It had the best accuracy (0.8828), F1 (0.8879) and ROC-AUC (0.9521) and fewer parameters than the LSTM. The LSTM is almost as good, and the difference between the two is small for a single run. The SimpleRNN is unstable and the worst model, and the Stacked LSTM costs about 75 percent more training time with no gain. The simple ANN baseline is only about 1.5 points less accurate and much cheaper. The custom tests also showed that the model fails on simple negation ("this film is not good") and sarcasm. See the section "Which Recurrent Cell Should We Use?" in the notebook for the full discussion.

## Installation
```bash
python -m venv venv
# Windows: venv\Scripts\activate     Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
pip install notebook
```

## How to run the notebook
1. Put `IMDB Dataset.csv` in the same folder as the notebook.
2. Start Jupyter: `jupyter notebook DL_PR5.ipynb`
3. Click Kernel > Restart & Run All.
The full run is slow on a CPU. In my run (one CPU core, no GPU) the training of all models took a few hours, mainly the LSTM and GRU models and the hidden-unit study. The notebook creates the `plots`, `results` and `models` folders by itself.

## GitHub upload instructions
```bash
git init
git add DL_PR5.ipynb DL_PR5.html README.md requirements.txt plots results
git commit -m "Add text cleaning, tokenisation and padding pipeline"
git add models
git commit -m "Add trained models and tokenizer"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPO.git
git push -u origin main
```
Create a public repository on GitHub first and replace the URL above. Make several meaningful commits (for example one for the preprocessing pipeline, one for the RNN forward pass and gradient analysis, and one for the LSTM, GRU, comparison table and inference function). Do not upload `IMDB Dataset.csv`.
