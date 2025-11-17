import sys
import pandas

sys.path.insert(1, '../notebooks/')
from load_data import DataLoader


def main():
    loader = DataLoader(base_path='../data')

    df = loader.load_mvsa_single()

    # Remove conflicting labels
    condition = ((df['text_sentiment'] == 'positive') & (df['image_sentiment'] == 'negative')) \
        | ((df['text_sentiment'] == 'negative') & (df['image_sentiment'] == 'positive'))
    df = df.drop(df[condition].index)

    print(len(df))

if __name__ == "__main__":
    main()