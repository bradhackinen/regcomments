from argparse import ArgumentParser
from pathlib import Path
import torch
import pandas as pd

from regcomments import config
from regcomments.org_extraction.code.org_extractor import MatchData, OrgExtractor


def main(args):

    print(f'Loading manual orgs from {args.manual_orgs}')
    manual_df = pd.read_csv(args.manual_orgs)

    if args.new_model:
        extractor = OrgExtractor()
    else:
        print(f'Loading extractor model from {args.load_model_from}')
        extractor = torch.load(args.load_model_from,map_location='cpu')
        extractor.to(args.device)

    match_data = list(MatchData(manual_df[['source_string','org_strings']].values,extractor,print_warnings=True))

    for c in ['gold','failed','feasible']:
        manual_df[c] = ['\n\n'.join('\n'.join(g[c]) for g in obs['match_groups']) for obs in match_data]

    print(f'Saving validation report as {args.report_file}')
    manual_df.to_csv(args.report_file,index=False)


if __name__ == "__main__":

    parser = ArgumentParser()

    parser.add_argument('--report_file',type=str,default=Path(config.project_dir)/'org_extraction'/'review'/'manual_orgs_validation.csv')
    parser.add_argument('--new_model',dest='new_model',action='store_true')
    parser.add_argument('--load_model_from',type=str,default=Path(config.data_dir)/'org_extraction'/'extractor_model.pkl')
    parser.add_argument('--manual_orgs',type=str,default=str(Path(config.project_dir)/'org_extraction'/'training_data'/'manual_orgs.csv'))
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
