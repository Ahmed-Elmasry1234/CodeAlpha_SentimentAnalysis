# CodeAlpha Task 4: Sentiment Analysis

Classifies airline tweets as **negative, neutral or positive**, detects **emotions**, and turns the results
into business insights.

**Author:** Ahmed Mohamed Abdelazeem · [LinkedIn](https://www.linkedin.com/in/ahmed-abdelazeem-770b2a384/) · [GitHub](https://github.com/Ahmed-Elmasry1234)

## Results (held-out test set, 2,851 tweets)
| Method | Accuracy | Macro-F1 |
|---|---|---|
| Majority-class baseline | 0.636 | 0.259 |
| VADER lexicon | 0.545 | 0.509 |
| **TF-IDF (word + character n-grams) + Linear SVM** | **0.817** | **0.757** |

- Negative F1 0.89, positive 0.73, neutral 0.65. Neutral is the hardest class (28% are predicted negative).
- Accuracy is **0.91 when annotators fully agreed** and 0.60 when they did not, so label ambiguity explains many errors.

![Confusion matrix](reports/confusion_matrix.png)

## Insights
![Sentiment by airline](reports/sentiment_by_airline.png)
![Complaints](reports/complaint_reasons.png)
![Emotions](reports/emotions.png)
![Daily trend](reports/daily_trend.png)

| Recommendation | Evidence |
|---|---|
| Fix customer-service response first | Largest identified complaint (2,885 tweets) |
| Plan communication for delays and cancellations | Second and third largest complaints |
| US Airways, American and United need most attention | 69-78% of their tweets are negative |
| Monitor daily volume and alert on spikes | Negative tweets peaked on 23 February |

## Method
1. Remove repeated tweet ids, empty texts and repeated texts (also those with conflicting labels), leaving 14,255.
2. Remove links and @mentions so the model cannot learn airline identity.
3. Stratified 80/20 split; choose the model by 5-fold cross-validation **on the training set only**.
4. Compare with a majority baseline and the VADER lexicon (standard ±0.05 threshold).
5. Detect eight emotions with the NRC lexicon, with negation handling and a documented stop list for
   airline-specific words (for example "united" and "lax").

## Run it
```bash
pip install -r requirements.txt
python train.py                                   # downloads data, trains, writes reports/
python predict.py "My flight is delayed again"
python predict.py --file reviews.csv --column review --output scored.csv
python -m pytest
```

## Limitations
- Trained on airline tweets from one week in February 2015; accuracy on product reviews or news is **not measured**.
- Twitter users over-represent complaints, so shares are not customer satisfaction rates.
- Lexicon emotions miss sarcasm, context and many word forms, and have not been evaluated against labels.
- A random split can share events between train and test; a time-based split would be a stricter test.

## Data and licences
CrowdFlower "Twitter US Airline Sentiment", downloaded from a public GitHub mirror and not redistributed here.
Check the dataset licence and the NRC Emotion Lexicon terms before any commercial use.
