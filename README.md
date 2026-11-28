# EXPLORATORY-DATA-ANALYSIS-EDA-

import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load data
df = pd.read_csv("student-mat.csv", sep=";")
print("Shape:", df.shape, "| Missing values:", df.isnull().sum().sum(), "| Duplicates:", df.duplicated().sum())

# 2. Descriptive statistics
cols = ["age","studytime","failures","absences","G1","G2","G3"]
desc = df[cols].describe().T
desc["median"] = df[cols].median()
desc["variance"] = df[cols].var()
desc["skewness"] = df[cols].skew()
desc["kurtosis"] = df[cols].kurt()
desc["mode"] = [df[c].mode()[0] for c in cols]
desc = desc[["count","mean","median","mode","std","variance","min","25%","75%","max","skewness","kurtosis"]].round(2)
print(desc.to_string()); desc.to_csv("desc.csv")

# 3. Histograms
fig, ax = plt.subplots(1,3, figsize=(13,3.8))
for a,c,col in zip(ax,["G1","G2","G3"],["#4C72B0","#55A868","#C44E52"]):
    sns.histplot(df[c], bins=range(0,22), kde=True, color=col, ax=a)
    a.axvline(df[c].mean(), color="k", ls="--", lw=1, label=f"Mean={df[c].mean():.2f}")
    a.set_title(f"Distribution of {c}"); a.legend()
plt.tight_layout(); plt.savefig("fig1_hist.png", dpi=150); plt.close()

# 4. Box plots
fig, ax = plt.subplots(1,2, figsize=(11,4))
sns.boxplot(data=df[["G1","G2","G3"]], ax=ax[0]); ax[0].set_title("Box plot of G1, G2, G3")
sns.boxplot(x="sex", y="G3", data=df, ax=ax[1]); ax[1].set_title("Final grade (G3) by sex")
plt.tight_layout(); plt.savefig("fig2_box.png", dpi=150); plt.close()

# 5. Scatter plots
fig, ax = plt.subplots(1,3, figsize=(13,3.8))
for a,(x,y) in zip(ax,[("G1","G3"),("G2","G3"),("absences","G3")]):
    sns.regplot(x=x, y=y, data=df, ax=a, scatter_kws={"alpha":.5,"s":18}, line_kws={"color":"red"})
    r = df[x].corr(df[y]); a.set_title(f"{x} vs {y} (r = {r:.2f})")
plt.tight_layout(); plt.savefig("fig3_scatter.png", dpi=150); plt.close()

# 6. Correlation
num = df.select_dtypes(include=np.number)
corr = num.corr()
plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size":6}, linewidths=.3)
plt.title("Correlation heatmap of numeric variables")
plt.tight_layout(); plt.savefig("fig4_heatmap.png", dpi=150); plt.close()
print(corr["G3"].drop("G3").sort_values(ascending=False).round(3))

# 7. Outliers (IQR method)
rows=[]
for c in ["age","absences","G1","G2","G3"]:
    q1,q3 = df[c].quantile([.25,.75]); iqr=q3-q1
    lo,hi = q1-1.5*iqr, q3+1.5*iqr
    out = df[(df[c]<lo)|(df[c]>hi)][c]
    rows.append([c,q1,q3,iqr,lo,hi,len(out),round(100*len(out)/len(df),2),out.min() if len(out) else "-",out.max() if len(out) else "-"])
o = pd.DataFrame(rows, columns=["Variable","Q1","Q3","IQR","Lower fence","Upper fence","No. of outliers","% outliers","Min outlier","Max outlier"])
print(o.to_string()); o.to_csv("outliers.csv", index=False)
print("G3==0 count:", (df.G3==0).sum(), "| of those G2==0:", ((df.G3==0)&(df.G2==0)).sum())

# impact of outliers
q1,q3=df.absences.quantile([.25,.75]); hi=q3+1.5*(q3-q1)
clean=df[df.absences<=hi]
print("absences-G3 r with outliers:", round(df.absences.corr(df.G3),3), "without:", round(clean.absences.corr(clean.G3),3))
print("mean absences with/without:", round(df.absences.mean(),2), round(clean.absences.mean(),2))
nz=df[df.G3>0]
print("G3 mean/std with zeros:", round(df.G3.mean(),2), round(df.G3.std(),2), "without:", round(nz.G3.mean(),2), round(nz.G3.std(),2))
print("G2-G3 r with zeros:", round(df.G2.corr(df.G3),3), "without:", round(nz.G2.corr(nz.G3),3))
fig, ax = plt.subplots(1,2, figsize=(11,4))
sns.boxplot(x=df["absences"], ax=ax[0], color="#DD8452"); ax[0].set_title("Outliers in absences")
sns.boxplot(x=df["G3"], ax=ax[1], color="#8172B3"); ax[1].set_title("Outliers in G3 (zero grades)")
plt.tight_layout(); plt.savefig("fig5_outliers.png", dpi=150); plt.close()

# categorical insight
print(df.groupby("studytime").G3.mean().round(2).to_dict())
print(df.groupby("failures").G3.mean().round(2).to_dict())
print(df.groupby("higher").G3.mean().round(2).to_dict())
print(df.groupby("sex").G3.agg(["mean","median","std"]).round(2))
