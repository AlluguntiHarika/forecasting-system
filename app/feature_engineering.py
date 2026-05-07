import holidays


def create_features(df):

    us_holidays = holidays.US()

    # lag features
    df['lag_1'] = df['sales'].shift(1)
    df['lag_4'] = df['sales'].shift(4)
    df['lag_8'] = df['sales'].shift(8)

    # rolling statistics
    df['rolling_mean_4'] = df['sales'].rolling(4).mean()

    df['rolling_std_4'] = df['sales'].rolling(4).std()

    # date features
    df['month'] = df.index.month
    df['quarter'] = df.index.quarter
    df['weekofyear'] = df.index.isocalendar().week

    # holiday feature
    df['is_holiday'] = df.index.map(
        lambda x: 1 if x in us_holidays else 0
    )

    # remove null rows
    df = df.dropna()

    return df