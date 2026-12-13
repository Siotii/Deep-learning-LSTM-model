
import os
import glob
import gpxpy
import pandas as pd

# 1. Folder containing your GPX files
folder = "DEEPLEARNING/activities"

# 2. Find all GPX files
gpx_files = glob.glob(os.path.join(folder, "*.gpx"))

all_points = []

# 3. Read every GPX file
for file in gpx_files:

    print("Processing:", os.path.basename(file))

    try:
        with open(file, "r", encoding="utf-8") as gpx_file:
            gpx = gpxpy.parse(gpx_file)

        point_number = 0

        for track in gpx.tracks:
            for segment in track.segments:

                for point in segment.points:

                    point_number += 1

                    all_points.append({
                        "activity_id": os.path.basename(file),
                        "point_number": point_number,
                        "latitude": point.latitude,
                        "longitude": point.longitude,
                        "elevation": point.elevation,
                        "timestamp": (
                            point.time.isoformat()
                            if point.time else None
                        )
                    })

    except Exception as e:
        print("Error processing", file, ":", e)

# 4. Convert to DataFrame
df = pd.DataFrame(all_points)

# 5. Remove records without GPS coordinates
df = df.dropna(
    subset=["latitude", "longitude"]
)

# 6. Save as CSV
output_file = "strava_gps_dataset.csv"

df.to_csv(output_file, index=False)

# 7. Display results
print("\nConversion completed!")
print("Total GPX files:", len(gpx_files))
print("Total GPS points:", len(df))
print("CSV saved as:", output_file)

print("\nDataset preview:")
print(df.head(10))
