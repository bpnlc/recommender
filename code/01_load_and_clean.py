import os
import pandas as pd

# 0. Determine project root and data paths
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
data_dir = os.path.join(base_dir, 'data', 'ml-100k')
output_dir = os.path.join(base_dir, 'data', 'processed')
os.makedirs(output_dir, exist_ok=True)

# 1. Confirm data directory exists
if not os.path.isdir(data_dir):
    raise FileNotFoundError(
        f"Data directory not found: {data_dir}.\n"
        "Please ensure you've extracted the MovieLens files into 'data/ml-100k'."
    )

# 2. Load raw data
ratings_cols = ['user_id', 'item_id', 'rating', 'timestamp']
ratings_path = os.path.join(data_dir, 'u.data')
if not os.path.isfile(ratings_path):
    raise FileNotFoundError(f"Ratings file not found: {ratings_path}")
ratings = pd.read_csv(
    ratings_path,
    sep='\t',
    names=ratings_cols,
    engine='python'
)

users_path = os.path.join(data_dir, 'u.user')
if not os.path.isfile(users_path):
    raise FileNotFoundError(f"Users file not found: {users_path}")
users = pd.read_csv(
    users_path,
    sep='|',
    names=['user_id','age','gender','occupation','zip_code'],
    engine='python'
)

items_cols = [
    'movie_id','title','release_date','video_release_date','IMDb_URL',
    'unknown','Action','Adventure','Animation','Children','Comedy','Crime',
    'Documentary','Drama','Fantasy','Film-Noir','Horror','Musical','Mystery',
    'Romance','Sci-Fi','Thriller','War','Western'
]
items_path = os.path.join(data_dir, 'u.item')
if not os.path.isfile(items_path):
    raise FileNotFoundError(f"Items file not found: {items_path}")
items = pd.read_csv(
    items_path,
    sep='|',
    names=items_cols,
    encoding='latin-1',
    engine='python'
)

# 3. Clean dataframes
# Ratings and users: drop duplicates and any rows with missing values
for df, name in zip([ratings, users], ['ratings','users']):
    before = len(df)
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)
    after = len(df)
    print(f"Cleaned {name}: dropped {before-after} rows")

# Items: drop duplicates, but keep rows even if metadata fields are missing; fill missing genre flags
before_items = len(items)
items = items.drop_duplicates()
# Fill missing metadata
items['release_date'] = items['release_date'].fillna('')
items['video_release_date'] = items['video_release_date'].fillna('')
# Fill genre flags with 0 and convert to int
genre_cols = items_cols[5:]
for col in genre_cols:
    items[col] = items[col].fillna(0).astype(int)
after_items = len(items)
print(f"Cleaned items: dropped {before_items-after_items} duplicate rows")

# 4. Merge and feature-engineer
df = ratings.merge(users, on='user_id')
df = df.merge(items, left_on='item_id', right_on='movie_id')

def extract_genres(row):
    return [genre for genre, flag in zip(genre_cols, row[genre_cols]) if flag == 1]

df['genres'] = df.apply(extract_genres, axis=1)

# 5. Save processed data
ratings_out = os.path.join(output_dir, 'ratings.csv')
meta_out = os.path.join(output_dir, 'ratings_with_metadata.csv')
df[['user_id','item_id','rating','timestamp']].to_csv(ratings_out, index=False)
df.to_csv(meta_out, index=False)

print('✅ Data loading and cleaning complete')
print(f'Processed files saved at: {output_dir}')
