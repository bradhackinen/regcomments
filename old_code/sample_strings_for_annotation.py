import os
from argparse import ArgumentParser
from pathlib import Path
import torch
import pandas as pd

from regcomments import config


def main(args):

    print('Loading source strings')
    strings_df = pd.read_csv(Path(config.data_dir)/'org_extraction'/'org_source_strings.csv')

    # strings_df = strings_df.rename(columns={'string':'source_string'})
    # strings_df.to_csv(Path(config.data_dir)/'org_extraction'/'org_source_strings.csv',index=False)

    print('Finding unannotated strings')
    manual_df = pd.read_csv(Path(config.project_dir)/'org_extraction'/'training_data'/'manual_orgs.csv')

    strings_df = strings_df[~strings_df['source_string'].isin(manual_df['source_string'])]

    print('Sampling from unannotated source strings')
    comments_df = pd.read_csv(Path(config.data_dir)/'comments.csv')
    comments_df['year'] = pd.to_numeric(comments_df['receive_date'].str.slice(0,4),errors='coerce')

    sample_df = comments_df[['comment_id','docket_id','agency_id','year']]

    sample_df = comments_df[comments_df['year'] >= 2004]

    sample_df = pd.merge(sample_df,strings_df,'left',on='comment_id')

    print(f'Found {len(sample_df)} unannotated source strings')

    if args.per_docket:
        print(f'Selecting max {args.per_docket} comments per docket')
        sample_df = sample_df.groupby('docket_id').sample(args.per_docket,replace=True).drop_duplicates()
        print(f'--> Sample size = {len(sample_df)}')

    if args.per_agency:
        print(f'Selecting max {args.per_agency} comments per agency')
        sample_df = sample_df.groupby('agency_id').sample(args.per_agency,replace=True).drop_duplicates()
        print(f'--> Sample size = {len(sample_df)}')

    if args.per_predicted or args.include_predicted:
        print(f'Selecting {args.per_predicted} comments per predicted org')
        extractor = torch.load(Path(config.data_dir)/'org_extraction'/'extractor_model.pkl')
        extractor.to(args.device)

        search_strings = set(sample_df['source_string'])

        extracted_df = pd.DataFrame([(result['source_string'],'\n\n'.join(sorted(set(result['extracted']))))
                                    for result in extractor.extract(search_strings)],
                                    columns=['source_string','predicted'])

        sample_df = pd.merge(sample_df,extracted_df,'left',on='source_string')

    if args.per_predicted:
        pred_org_df = sample_df.groupby('predicted').sample(args.per_predicted,replace=True).drop_duplicates()

        pred_no_org_df = sample_df[sample_df['predicted'].apply(len) == 0]
        if len(pred_no_org_df) > len(pred_org_df):
            pred_no_org_df = pred_no_org_df.sample(len(pred_org_df))

        sample_df = pd.concat([pred_org_df,pred_no_org_df])

        print(f'--> Sample size = {len(sample_df)}')

        # sample_df['manual_orgs'] = [tuple(sorted(set(s.strip() for s in org_string.split('\n') if s.strip()))) for org_string in sample_df['org_strings']]

    # strings_df = strings_df[strings_df['comment_id'].isin(sample_df)]

    print(f'Selecting final {args.n} comments')
    sample_df = sample_df.sample(args.n)

    # for sample in range(args.n_samples):
    #     if args.per_docket:
    #         strings_df['docket_id'] = [c.rsplit('-',1)[0] for c in strings_df['comment_id']]
    #         strings_df = strings_df.groupby('docket_id').sample(args.per_docket,replace=True).drop_duplicates()
    #         strings_df = strings_df.sample(1000)
    #         strings_df.drop('docket_id',axis=1)

    # format as training data
    sample_df['link'] = 'https://www.regulations.gov/comment/' + sample_df['comment_id']
    sample_df['notes'] = ''

    if args.include_predicted:
        sample_df['org_strings'] = sample_df['predicted']
    else:
        sample_df['org_strings'] = ''

    sample_df = sample_df[['comment_id','link','source_string','org_strings','notes']]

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

    parser.add_argument('--per_docket',type=int,default=10)
    parser.add_argument('--per_agency',type=int,default=10000)
    parser.add_argument('--per_predicted',type=int,default=1)
    parser.add_argument('--include_predicted',dest='include_predicted',action='store_true')
    parser.add_argument('--n',type=int,default=1000)
    parser.add_argument('--save_dir',type=str,default=Path(config.project_dir)/'org_extraction'/'review')
    parser.add_argument('--save_file',type=str)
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
