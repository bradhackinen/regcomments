from argparse import ArgumentParser
from pathlib import Path
import torch
import pandas as pd

from regcomments import config
from regcomments.org_extraction.code import org_extractor,source_strings


def main(args):

    path = Path(config.data_dir)/'org_extraction'

    if args.build_source_strings:
        print('Building source strings')
        source_strings.build_source_strings(args)

    if args.build_training_data:
        manual_df = pd.read_csv(args.manual_orgs)
        train_df,validate_df,test_df = org_extractor.build_training_data(manual_df)

        train_df.to_csv(path/'train.csv',index=False)
        validate_df.to_csv(path/'validate.csv',index=False)
        test_df.to_csv(path/'test.csv',index=False)

    else:
        train_df = pd.read_csv(path/'train.csv')
        validate_df = pd.read_csv(path/'validate.csv')
        test_df = pd.read_csv(path/'test.csv')

    if args.train_extractor or args.train_only:

        print('Training org extractor')
        extractor = org_extractor.OrgExtractor(**config.org_extractor_args)
        extractor.to(args.device)

        # if args.pretrain_extractor_head:
        #     # First pass with frozen transformer model
        #     extractor.transformer.requires_grad_(False)
        #     extractor.train_extractor(train_df,validate_df,**config.org_extractor_training_args)
        #     extractor.transformer.requires_grad_(True)

        extractor.train_extractor(train_df,validate_df,**config.org_extractor_training_args)

        print(f'Saving trained extractor model as {args.save_model_as}')

        torch.save(extractor,args.save_model_as)

    else:
        print(f'Loading extractor model from {args.load_model_from}')
        extractor = torch.load(args.load_model_from)
        extractor.__dict__.update(config.org_extractor_args)
        extractor.to(args.device)

    if not args.no_extractor_test:

        test_results_df,test_scores = extractor.test_extractor(test_df,print_match_warnings=False)

        print('\nTest scores:')
        print('\t'+'\n\t'.join(f'{k}: {v}' for k,v in test_scores.items()))

    if args.extractor_test_only or args.train_only:
        return

    print(f'Loading source strings from {args.source_strings}')
    source_df = pd.read_csv(args.source_strings)

    # Allow source_string column to be named "string"  (for backwards compatibility)
    source_df = source_df.rename(columns={'string':'source_string'})

    # # Allow org_strings column to be named "org_string"  (for backwards compatibility)
    # source_df = source_df.rename(columns={'org_string':'org_strings'})

    if args.sample:
        print(f'Taking sample of {args.sample} source strings')
        source_df = source_df.sample(args.sample)

    print('Extracting org strings')
    # We only need to run the extractor on unique strings
    search_strings = set(source_df['source_string'])

    # extracted_df = pd.DataFrame([(result['source_string'],m,result['entropy'])
    #                             for result in extractor.extract(search_strings,get_entropy=True)
    #                             for m in result['extracted']],
    #                             columns=['source_string','org_string','entropy'])

    extracted_df = pd.DataFrame([(result['source_string'],'\n\n'.join(sorted(set(result['extracted']))),result['entropy'])
                                for result in extractor.extract(search_strings,get_entropy=True)],
                                columns=['source_string','org_strings','entropy'])

    print(f'Saving extracted org strings (n={len(extracted_df)}) as {args.save_extracted_as}')
    extracted_df.to_csv(args.save_extracted_as,index=False)

    extracted_df['source_strings'].apply(lambda s:s.split('\n\n'))

    extracted_df = extracted_df.explode('source_strings')

    # # Filter out bad org matches
    # print('Filtering extracted org strings')
    # extracted_df = extracted_df[extracted_df['org_string'].str.len() > 1]
    # extracted_df = extracted_df[~extracted_df['org_string'].str.isdigit()]

    with open(Path(config.project_dir)/'org_extraction'/'training_data'/'bad_orgs.txt','r') as f:
        bad_orgs = [s.lower().strip() for s in f.readlines()]

    extracted_df = extracted_df[~extracted_df['org_string'].str.lower().isin(bad_orgs)]

    print('Building comment org table')
    comment_orgs_df = pd.merge(source_df,extracted_df,on='source_string') \
                            .drop('source_string',axis=1)

    print(f"Saving org table as {dir/'comment_orgs.csv'}")
    comment_orgs_df.to_csv(dir/'comment_orgs.csv',index=False)


if __name__ == "__main__":

    parser = ArgumentParser()

    parser.add_argument('--source_strings',type=str,default=Path(config.data_dir)/'org_extraction'/'org_source_strings.csv')
    parser.add_argument('--save_extracted_as',type=str,default=Path(config.data_dir)/'org_extraction'/'extracted_org_strings.csv')
    parser.add_argument('--save_model_as',type=str,default=Path(config.data_dir)/'org_extraction'/'extractor_model.pkl')
    parser.add_argument('--load_model_from',type=str,default=Path(config.data_dir)/'org_extraction'/'extractor_model.pkl')
    parser.add_argument('--manual_orgs',type=str,default=str(Path(config.project_dir)/'org_extraction'/'training_data'/'manual_orgs.csv'))
    parser.add_argument('--test_source_strings',action='store_true',dest='test_source_strings')
    parser.add_argument('--build_source_strings',dest='build_source_strings',action='store_true')
    parser.add_argument('--build_training_data',dest='build_training_data',action='store_true')
    parser.add_argument('--build_org_table',dest='build_org_table',action='store_true')
    parser.add_argument('--train_extractor',dest='train_extractor',action='store_true')
    parser.add_argument('--train_only',dest='train_only',action='store_true')
    parser.add_argument('--pretrain_extractor_head',dest='pretrain_extractor_head',action='store_true')
    parser.add_argument('--sample',type=int)
    parser.add_argument('--no_extractor_test',dest='no_extractor_test',action='store_true')
    parser.add_argument('--extractor_test_only',dest='extractor_test_only',action='store_true')
    parser.add_argument('--device',type=str,default=config.org_extractor_args.get('device','cpu'))

    args = parser.parse_args()

    main(args)
