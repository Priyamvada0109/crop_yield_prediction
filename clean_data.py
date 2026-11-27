import pandas as pd
#read the csv file and assign it a name df
df = pd.read_csv("India Agriculture Crop Production.csv")
#print the number of rows and cols in the dataset 
#convert the dataset in data frames
print(df.shape)
#print the cols name and combine them
print(df.columns.tolist())
#collect only mp data
mp = df[df["State"].str.strip()=="Madhya Pradesh"]
#checking if it is sorted or not
print(mp.shape)
#staring ke 20 unique values show karega
print(mp["District"].unique()[:20])
#remove districts of chhatisgarh
ch_districts = ["BASTAR", "BILASPUR", "DANTEWADA", "DHAMTARI","DURG","JANJGIR-CHAMPA", "JASHPUR", "KABIRDHAM", "KANKER","KOREA","KORBA", "MAHASAMUND", "RAIPUR", "RAJNANDGAON", "SURGUJA"]
#remove the districts of chhatisgarh from mp data
mp = mp[~mp["District"].isin(ch_districts)]
print("BACHA HUA DATA",[d for d in mp['District'].unique() if d in ['JANJGIR-CHAMPA','KORBA','KOREA']])
print(mp.shape)
#remove missing values in production
mp = mp.dropna(subset=["Production"])
#remove invalid values in yield
mp = mp[mp["Yield"]>0]
print(mp.shape)

#check how year column looks
print(mp["Year"].unique()[:5])
mp ["Year"] = mp["Year"].str[:4].astype(int)
print(mp["Year"].unique()[:5])
print(mp["Year"].dtype)






#loading the new crop file with rainfall data
rainfall_df = pd.read_csv("crop_yield.csv")
print(rainfall_df.shape)
print(rainfall_df.columns.tolist())
#filtering data of only mp
rain_mp = rainfall_df[rainfall_df["State"].str.strip() ==  "Madhya Pradesh"]
print(rain_mp.shape)

#name crop year to year to merge both files
rain_mp = rain_mp.rename(columns = {"Crop_Year" : "Year"})
#finding avg rainfall for each district and year
rain_mp_yearly = rain_mp.groupby("Year")[["Annual_Rainfall", "Fertilizer", "Pesticide"]].mean().reset_index()
print(rain_mp_yearly.head())
print(rain_mp_yearly.shape)





#merging both files
merged = mp.merge(rain_mp_yearly, on = "Year", how = "left")
print(merged.shape)
print(merged.head())

print(merged["Annual_Rainfall"].isnull().sum())

merged.to_csv("mp_district_crop_data_final.csv", index = False)


print(mp['District'].nunique())