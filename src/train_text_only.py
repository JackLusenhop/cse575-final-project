import sys
import pandas

sys.path.insert(1, '../notebooks/')
from load_data import DataLoader


def main():
    loader = DataLoader(base_path='../data')

    mvsa_single = loader.load_mvsa_single()
    print(mvsa_single.loc[:,['col1', 'col3']].head())

if __name__ == "__main__":
    main()