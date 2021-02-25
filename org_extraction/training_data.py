from pathlib import Path
import pandas as pd


from regcomments.config import data_dir,project_dir,extractor_args



def build_training_data():

    """
    Use manually created org extraction data to create train/test/validate samples
    """

    manual_df = pd.read_csv(Path(project_dir)/'org_extraction'/'manual_train.csv')

    # Set up an 90-10 split for train-validation samples using manual training data
    train_df = manual_df.sample(frac=0.9)

    val_df = manual_df[~manual_df['string'].isin(train_df['string'])]


    train_df.to_csv(Path(data_dir)/'org_extraction'/'train.csv')
    val_df.to_csv(Path(data_dir)/'org_extraction'/'validation.csv')


def extrapolate_training_data():

    """
    Use low-entropy (high certainty) predicted matches from to construct
    "extrapolated" training data.
    """



    # model1_matches_df['entropy'].describe()

    strong_matches_df = model1_matches_df[model1_matches_df['entropy'] < model1_matches_df['entropy'].mean()]


    extrapolated_df = pd.merge(source_df[source_df['source'].isin(['head','tail'])],
                                strong_matches_df.drop(['source'],axis=1),
                                on='comment_id')

    extrapolated_df = extrapolated_df[['string','source','match']].drop_duplicates()

    extrapolated_df['match_found'] = [(m in s) for s,m in extrapolated_df[['string','match']].itertuples(index=False)]

    extrapolated_df = extrapolated_df[extrapolated_df['match_found']].drop('match_found',axis=1)

    extrapolated_df.groupby('string')['match'].nunique()

    extrapolated_df = extrapolated_df.groupby(['match','source']).head(3)

    extrapolated_df['string'] = extrapolated_df['source'] + ': ' + extrapolated_df['string']

    extrapolated_df = extrapolated_df \
                            .drop('source',axis=1) \
                            .rename(columns={'match':'matches'})



    # Split into 80-10-10 train, validate and test sets for model2
    extrapolated_df['fold'] = np.random.randint(0,10,len(extrapolated_df))


    model2_train_df = extrapolated_df[extrapolated_df['fold']>1].drop('fold',axis=1)
    model2_val_df = extrapolated_df[extrapolated_df['fold']==0].drop('fold',axis=1)
    model2_test_df = extrapolated_df[extrapolated_df['fold']==1].drop('fold',axis=1)

    model2_train_df.to_csv(Path(data_dir)/'org_extraction'/'model2_train.csv',index=False)
    model2_val_df.to_csv(Path(data_dir)/'org_extraction'/'model2_validation.csv',index=False)
    model2_test_df.to_csv(Path(data_dir)/'org_extraction'/'model2_test.csv',index=False)
