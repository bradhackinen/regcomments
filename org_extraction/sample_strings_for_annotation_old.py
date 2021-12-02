import os
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from regcomments.config import data_dir,project_dir


def main(args):
    print('Loading source strings')
    source_df = pd.read_csv(Path(data_dir)/'org_extraction'/'org_source_strings.csv')

    print('Finding unannotated strings')
    strings_df = source_df[['string','source']].drop_duplicates()

    manual_train_df = pd.read_csv(Path(project_dir)/'org_extraction'/'training_data'/'manual_train.csv')
    manual_test_df = pd.read_csv(Path(project_dir)/'org_extraction'/'training_data'/'manual_test.csv')

    strings_df = strings_df[~strings_df['string'].isin(manual_train_df['string'])]
    strings_df = strings_df[~strings_df['string'].isin(manual_test_df['string'])]

    print('Sampling from unique source strings')
    strings_df = strings_df.sample(frac=1)

    for sample in range(args.n_samples):
        if args.per_source:
            sample_df = strings_df.groupby('source').head(args.n)
        else:
            sample_df = strings_df.head(args.n)

        sample_df = sample_df.sort_values('source')

        # format as training data
        sample_df['org_strings'] = ''

        if not os.path.isdir(args.save_dir):
            os.mkdir(args.save_dir)

        if not args.save_file:
            # Find an unused file path
            for i in range(9999):
                f = Path(args.save_dir)/f'sample_{i}.csv'
                if not os.path.isfile(f):
                    break
        else:
            f = Path(args.save_dir)/args.save_file

        print(f'Saving sample as {f}')
        sample_df.to_csv(f,index=False)


if __name__ == "__main__":

    parser = ArgumentParser()

    parser.add_argument('--per_source',dest='per_source',action='store_true')
    parser.add_argument('--n',type=int,default=1000)
    parser.add_argument('--save_dir',type=str,default=Path(project_dir)/'org_extraction'/'review')
    parser.add_argument('--save_file',type=str)
    parser.add_argument('--n_samples',type=int,default=1)

    args = parser.parse_args()

    main(args)





    if args.test_source_strings:
        save_dir = Path(project_dir)/'test'/'org_extraction'
    else:
        save_dir = Path(config.data_dir)/'org_extraction'

    if not os.path.isdir(save_dir):
        os.mkdir(save_dir)

    print(f'Saving source strings as {save_dir/"org_source_strings.csv"}')
    source_df = pd.read_csv(save_dir/'org_source_strings.csv')


source_df['source'].value_counts()
