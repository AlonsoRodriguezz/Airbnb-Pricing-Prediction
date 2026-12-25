from sklearn.model_selection import GroupShuffleSplit
from airbnb_pricing.loader import Loader
from airbnb_pricing.preprocess import Transformer
from airbnb_pricing.feature_engineering import PersonsPerBedroom, MetroToCenterRatio, LocationScore, HostTier, RatingIndex
from airbnb_pricing.train import LGBM
from airbnb_pricing.metrics import Results

def main():
    SEED = 911122506

    CAT_COLS = ['city', 'room_type']
    BASE_NUM_COLS = [
        'person_capacity', 'host_is_superhost', 'multi', 'biz', 'cleanliness_rating', 'guest_satisfaction_overall', 
        'bedrooms', 'dist', 'metro_dist', 'attr_index_norm', 'rest_index_norm', 'is_weekend'
    ]
    FE_COLS = ['persons_per_bedroom', 'metro_to_center_ratio', 'location_score', 'host_tier', 'rating_index']
    params = {}
    
    data = Loader('data/airbnb_europe.csv').load_data()

    groups = data.groupby(['lat', 'lng']).ngroup()
    X, y = data.drop(columns=['realSum']), data['realSum']
    tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))
    X_train, y_train, g_train = X.iloc[tr_idx], y.iloc[tr_idx], groups.iloc[tr_idx]
    X_test, y_test = X.iloc[te_idx], y.iloc[te_idx]

    steps = [
        ('persons_per_bedroom', PersonsPerBedroom()),
        ('metro_to_center_ratio', MetroToCenterRatio()),
        ('location_score', LocationScore()),
        ('host_tier', HostTier()),
        ('rating_index', RatingIndex()),
        ('transformer', Transformer(cat_cols=CAT_COLS, num_cols=BASE_NUM_COLS + FE_COLS))
    ]   

    model = LGBM(steps, params, SEED)
    model.hyperparameter_tuning(X_train, y_train, g_train, n_trials=30)

    model.fit(X_train, y_train)
    model.save_model('artifacts/model.pkl')
    
    y_pred = model.predict(X_test)
    results = Results().generate_results(y_test, y_pred)
    print(results)


if __name__ == '__main__':
    main()