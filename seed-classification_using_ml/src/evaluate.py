
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv("predictions.csv")  # must contain columns: label, pred
print(classification_report(df.label, df.pred, digits=3))
print(confusion_matrix(df.label, df.pred))
