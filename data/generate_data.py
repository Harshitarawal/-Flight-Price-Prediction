import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

np.random.seed(42)
random.seed(42)

airlines = ['IndiGo', 'Air India', 'SpiceJet', 'Vistara', 'GoAir', 'AirAsia']
sources = ['Delhi', 'Mumbai', 'Bangalore', 'Chennai', 'Kolkata']
destinations = ['Delhi', 'Mumbai', 'Bangalore', 'Chennai', 'Kolkata', 'Hyderabad', 'Pune']
stops_list = ['non-stop', '1 stop', '2+ stops']
classes = ['Economy', 'Business']
dep_times = ['Early Morning', 'Morning', 'Afternoon', 'Evening', 'Night', 'Late Night']

def random_date(start, end):
    delta = end - start
    return start + timedelta(days=random.randint(0, delta.days))

rows = []
n = 3000
start = datetime(2023, 3, 1)
end   = datetime(2024, 6, 30)

for _ in range(n):
    src = random.choice(sources)
    dst = random.choice([d for d in destinations if d != src])
    airline = random.choice(airlines)
    stops = random.choices(stops_list, weights=[50, 35, 15])[0]
    flight_class = random.choices(classes, weights=[80, 20])[0]
    dep_time = random.choice(dep_times)
    book_date = random_date(start, end)
    travel_date = book_date + timedelta(days=random.randint(1, 90))
    days_before = (travel_date - book_date).days

    base_price = random.uniform(2500, 5000)
    if airline in ['Vistara', 'Air India']:   base_price *= 1.3
    if flight_class == 'Business':            base_price *= 2.5
    if stops == 'non-stop':                   base_price *= 1.2
    elif stops == '2+ stops':                 base_price *= 0.85
    if dep_time in ['Early Morning', 'Late Night']: base_price *= 0.90
    if days_before <= 3:                      base_price *= 1.8
    elif days_before <= 7:                    base_price *= 1.4
    elif days_before <= 14:                   base_price *= 1.15
    elif days_before >= 60:                   base_price *= 0.85
    if travel_date.weekday() in [4, 5]:       base_price *= 1.1
    base_price += random.gauss(0, 500)
    price = max(1500, round(base_price, 2))

    duration_h = random.randint(1, 4)
    duration_m = random.choice([0, 15, 30, 45])

    rows.append({
        'airline':          airline,
        'source_city':      src,
        'destination_city': dst,
        'departure_time':   dep_time,
        'stops':            stops,
        'class':            flight_class,
        'booking_date':     book_date.strftime('%Y-%m-%d'),
        'travel_date':      travel_date.strftime('%Y-%m-%d'),
        'days_before_travel': days_before,
        'duration_hours':   duration_h,
        'duration_minutes': duration_m,
        'total_duration_mins': duration_h*60 + duration_m,
        'price':            price,
    })

df = pd.DataFrame(rows)
df.to_csv('/home/claude/portfolio/flight-price-prediction/data/flight_prices.csv', index=False)
print(f"Generated {len(df)} rows. Price range: ₹{df.price.min():,.0f} – ₹{df.price.max():,.0f}")
print(df.head(3).to_string())
