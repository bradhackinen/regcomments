from argparse import ArgumentParser
from pathlib import Path
import torch
import pandas as pd

from regcomments import config


def main(args):

    print(f'Loading sample from {Path(args.sample_dir)/args.sample_file}')
    sample_df = pd.read_csv(Path(args.sample_dir)/args.sample_file)

    if 'org_strings' in sample_df.columns:
        sample_df = sample_df.drop('org_strings',axis=1)

    print(f'Loading extractor model from {args.load_model_from}')
    extractor = torch.load(args.load_model_from,map_location='cpu')
    extractor.to(args.device)

    search_strings = set(sample_df['source_string'])

    print('Extracting orgs')
    extracted_df = pd.DataFrame([(result['source_string'],'\n\n'.join(sorted(set(result['extracted']))))
                                for result in extractor.extract(search_strings)],
                                columns=['source_string','org_strings'])

    sample_df = pd.merge(sample_df,extracted_df,'left',on='source_string')

    save_file = args.sample_file.replace('.csv','_predicted.csv')

    print(f'Saving sample predictions {Path(args.sample_dir)/save_file}')
    sample_df.to_csv(Path(args.sample_dir)/save_file,index=False)


if __name__ == "__main__":

    parser = ArgumentParser()

    parser.add_argument('--sample_dir',type=str,default=Path(config.project_dir)/'org_extraction'/'review')
    parser.add_argument('--sample_file',type=str)
    parser.add_argument('--load_model_from',type=str,default=Path(config.data_dir)/'org_extraction'/'extractor_model.pkl')
    parser.add_argument('--device',type=str,default=config.org_extractor_args.get('device','cpu'))

    args = parser.parse_args()

    main(args)


#
# comments_df['gov'] = comments_df['gov_agency_type'].notnull()
#
#
# comments_df = comments_df[comments_df['year'] >= 2004]
# comments_df = comments_df[comments_df['year'] <= 2022]
#
# comments_df.groupby(['year'])[['gov']].mean()
#
#
# comments_df.groupby(['agency_id'])[['gov']].mean().sort_values('gov',ascending=False).head(50)
#
#
# comments_df[comments_df['gov']][['gov_agency_type','gov_agency','organization']].sample(20)
#
# comments_df[comments_df['gov'] & comments_df['organization'].str.startswith("OCEAN'S SHIP INC")]
