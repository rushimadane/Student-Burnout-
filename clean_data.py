import pandas as pd

# 1. Config
input_file = "new2.csv"       # Reading your NEW dataset
output_file = "final_data.csv" # The clean file to generate

try:
    df = pd.read_csv(input_file)
    print(f"Original Row Count: {len(df)}")
except FileNotFoundError:
    print(f"Error: {input_file} not found. Make sure it is in this folder.")
    exit()

# 2. Fix Column Names (Strip whitespace)
df.columns = df.columns.str.strip()

# 3. Drop rows with MISSING values in critical columns
critical_cols = [
    'Burnout mini-scale', 
    'Procrastination Level (1–5)', 
    'Attendance Band', 
    'Average Daily Screen Time (hrs)',
    'Sleep Hours per night (avg)'
]
df_clean = df.dropna(subset=critical_cols)

# 4. Logic Check: Remove impossible time claims (> 168 hours/week)
def is_time_valid(row):
    try:
        # Multiply daily stats by 7 to get weekly totals
        sleep_weekly = float(row['Sleep Hours per night (avg)']) * 7
        screen_weekly = float(row['Average Daily Screen Time (hrs)']) * 7
        study_weekly = float(row['Study Hours per week'])
        
        total_hours = sleep_weekly + screen_weekly + study_weekly
        
        # 168 hours in a week. If total > 168, data is fake/wrong.
        if total_hours > 168: 
            return False 
        return True
    except ValueError:
        return False # Drop bad number formats

# Apply the logic filter
df_clean = df_clean[df_clean.apply(is_time_valid, axis=1)]

# 5. Save the clean file
df_clean.to_csv(output_file, index=False)

print("-" * 30)
print(f"Cleaned Data Saved to: {output_file}")
print(f"New Row Count: {len(df_clean)}")
print(f"Removed {len(df) - len(df_clean)} bad rows.")
print("-" * 30)