from pathlib import Path
import pandas as pd
import re

import regcomments.config as config


def build_training_data(seed=1):
    """
    Use manually created org extraction data to create train/test/validate samples
    """

    manual_df = pd.read_csv(Path(config.project_dir)/'org_extraction'/'training_data'/'manual_orgs.csv')

    manual_df = manual_df[['source_string','org_strings']].drop_duplicates()

    # Hack: Remove ACRONYMS
    # manual_df['org_strings'] = [re.sub(r'(?<=\S\n)[A-Z]+(\n|$)','',s) for s in manual_df['org_strings'].fillna('')]

    print(f'Found {len(manual_df)} unique training observations in manual_orgs.csv')

    manual_df = manual_df.sample(frac=1,random_state=seed).reset_index()

    manual_df = manual_df.drop_duplicates('org_strings')

    n_train = len(manual_df)//10
    n_validate = len(manual_df)//10

    test_df = manual_df.loc[0:n_train-1,:]
    val_df = manual_df.loc[n_train:n_train+n_validate-1,:]
    train_df = manual_df.loc[n_train+n_validate:,:]

    train_df.to_csv(Path(config.data_dir)/'org_extraction'/'train.csv')
    val_df.to_csv(Path(config.data_dir)/'org_extraction'/'validate.csv')
    test_df.to_csv(Path(config.data_dir)/'org_extraction'/'test.csv')

    print(f'Generated train/val/test data with {len(train_df)}/{len(val_df)}/{len(test_df)} obs')


# manual_df[manual_df['org_strings'].str.contains('Nuclear Energy Institute')]


# def extrapolate_training_data():
#     """
#     Use low-entropy (high certainty) predicted matches from to construct
#     "extrapolated" training data.
#     """
#
#     # model1_matches_df['entropy'].describe()
#
#     strong_matches_df = model1_matches_df[model1_matches_df['entropy'] < model1_matches_df['entropy'].mean()]
#
#
#     extrapolated_df = pd.merge(source_df[source_df['source'].isin(['head','tail'])],
#                                 strong_matches_df.drop(['source'],axis=1),
#                                 on='comment_id')
#
#     extrapolated_df = extrapolated_df[['string','source','match']].drop_duplicates()
#
#     extrapolated_df['match_found'] = [(m in s) for s,m in extrapolated_df[['string','match']].itertuples(index=False)]
#
#     extrapolated_df = extrapolated_df[extrapolated_df['match_found']].drop('match_found',axis=1)
#
#     extrapolated_df.groupby('string')['match'].nunique()
#
#     extrapolated_df = extrapolated_df.groupby(['match','source']).head(3)
#
#     extrapolated_df['string'] = extrapolated_df['source'] + ': ' + extrapolated_df['string']
#
#     extrapolated_df = extrapolated_df \
#                             .drop('source',axis=1) \
#                             .rename(columns={'match':'matches'})
#
#     # Split into 80-10-10 train, validate and test sets for model2
#     extrapolated_df['fold'] = np.random.randint(0,10,len(extrapolated_df))
#
#
#     model2_train_df = extrapolated_df[extrapolated_df['fold']>1].drop('fold',axis=1)
#     model2_val_df = extrapolated_df[extrapolated_df['fold']==0].drop('fold',axis=1)
#     model2_test_df = extrapolated_df[extrapolated_df['fold']==1].drop('fold',axis=1)
#
#     model2_train_df.to_csv(Path(config.data_dir)/'org_extraction'/'model2_train.csv',index=False)
#     model2_val_df.to_csv(Path(config.data_dir)/'org_extraction'/'model2_validation.csv',index=False)
#     model2_test_df.to_csv(Path(config.data_dir)/'org_extraction'/'model2_test.csv',index=False)
#
#
# def sample_for_annotation():
#
#     source_df = pd.read_csv(Path(config.data_dir)/'org_extraction'/'org_source_strings.csv',index=False)


if __name__ == "__main__":
    build_training_data()
