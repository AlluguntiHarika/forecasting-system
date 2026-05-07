import pandas as pd


def load_data(path):

    df = pd.read_excel(path)

    df.columns = ['state', 'date', 'sales', 'category']

    df['date'] = pd.to_datetime(df['date'])

    df = df.sort_values(['state', 'date'])

    return df


def preprocess_state(df, state_name):

    state_df = df[df['state'] == state_name].copy()

    state_df = state_df.set_index('date')

    # weekly frequency
    state_df = state_df.asfreq('W')

    # fill missing sales
    state_df['sales'] = state_df['sales'].interpolate()

    return state_df