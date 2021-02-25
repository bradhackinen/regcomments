from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from regcomments.config import data_dir,project_dir,extractor_args
from regcomments.org_extraction import org_extractor,source_strings,training_data


path = Path(data_dir)/'org_extraction'


def main(args):

    '''
    Warning: running this script requires a lot of time and computing resources.
    '''

    if args.build_source_strings:
        print('Building source strings')
        source_strings.build_source_strings()

    if args.build_training_data:
        print('Building training data')
        training_data.build_training_data()

    if args.train_extractor:
        print('Training org extractor')
        extractor_model = org_extractor.train_extractor(
            [
                '--train_file',path/'train.csv',
                '--validation_file',path/'validation.csv',
                '--test_file',Path(project_dir)/'org_extraction'/'manual_test.csv',
                '--save_as',path/'extractor_model.chkpt',

            ]
            + extractor_args
        )

    else:
        print('Loading extractor')
        extractor_model = org_extractor.OrgExtractor().load_from_checkpoint(path/'extractor_model.chkpt')

    print('Loading source strings')
    source_df = pd.read_csv(path/'org_source_strings.csv')

    if args.test_sample:
        print(f'Taking test sample of {args.test_sample} source strings')
        source_df = source_df.sample(args.test_sample)


    print('Extracting org strings')

    # We only need to run the extractor on unique strings
    search_strings = set(source_df['string'])

    extracted_df = pd.DataFrame([(result['string'],m,result['entropy'])
                                for result in extractor_model.extract(search_strings,get_entropy=True)
                                for m in result['matches']],
                            columns=['string','match','entropy'])


    print(f'Saving string matches (n={len(extracted_df)})')
    extracted_df.to_csv(path/'string_matches.csv',index=False)


    print(f'Building commenter org table')
    commenter_orgs_df = pd.merge(source_df,extracted_df,on='string') \
                            .drop('string',axis=1)

    save_file = Path(data_dir)/'commenter_orgs.csv'
    print('Saving as commenter_orgs.csv')
    commenter_orgs_df.to_csv(save_file,index=False)




if __name__ == "__main__":

    parser = ArgumentParser()

    parser.add_argument('--build_source_strings',dest='build_source_strings',action='store_true')
    parser.add_argument('--build_training_data',dest='build_training_data',action='store_true')
    parser.add_argument('--train_extractor',dest='train_extractor',action='store_true')
    parser.add_argument('--test_sample',type=int)

    args = parser.parse_args()

    main(args)
