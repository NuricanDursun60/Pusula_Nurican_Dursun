# Gerekli kütüphaneleri içe aktarıyoruz
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def load_data(path):
    return pd.read_excel(path)

# Veri setinin ilk keşfini gerçekleştiriyoruz. Bu bölümde önemli olan kısım eksik verilerin tespitidir.
def initial_exploration(df):
    print(df.shape)
    print(df.info())
    print(df.isnull().sum())

#Eksik verileri dolduruyoruz ve TedaviSuresi sütunundaki boş değerleri kaldırıyoruz. TedaviSuresi sütunundaki verileri medyan ile ya da rastgele doldurmama sebebimiz ise tedavi süresinin target olmasıdır.
def clean_data(df):
    df = df.dropna(subset=["TedaviSuresi"])
    df = df.fillna({
        "Yas": df["Yas"].median(),
        "Cinsiyet": "None",
        "KanGrubu": "None",
        "Uyruk": "None",
        "Bolum": "None",
        "KronikHastalik": "None",
        "Alerji": "None",
        "Tanilar": "None",
        "UygulamaYerleri": "None"
    })
    return df

# TedaviSuresi sütunundaki veriler object olduğundan dolayı daha iyi sonuçlar almak için sayısal veriyi çıkartıyoruz.
def extract_numeric_treatment(df):
    df["TedaviSuresi_Sayi"] = df["TedaviSuresi"].str.extract(r'(\d+)').astype(float)
    return df

# Veriyi görselleştiriyoruz. Görselleştirme kısmında birden farklı grafik türü kullandık. Bunun sebebi ise verinin farklılığıdır.
def visualize_data(df):
    plt.figure(figsize=(8, 5))
    df["Yas"].hist(bins=20)
    plt.title("Yaş Dağılımı")
    plt.xlabel("Yaş")
    plt.ylabel("Frekans")
    plt.show()

    plt.figure(figsize=(8, 5))
    df["Cinsiyet"].value_counts().plot(kind="bar")
    plt.title("Cinsiyet Dağılımı")
    plt.xlabel("Cinsiyet")
    plt.ylabel("Frekans")
    plt.show()

    plt.figure(figsize=(8, 6))
    sns.heatmap(df[["Yas", "TedaviSuresi_Sayi"]].corr(), annot=True, cmap="Blues")
    plt.title("Korelasyon Matrisi")
    plt.show()

    kategorik_sutunlar = ["Cinsiyet", "KanGrubu", "Uyruk", "Bolum"]
    for col in kategorik_sutunlar:
        plt.figure(figsize=(10, 5))
        sns.boxplot(x=col, y="TedaviSuresi_Sayi", data=df)
        plt.title(f"{col} ve Tedavi Süresi Dağılımı")
        plt.xlabel(col)
        plt.ylabel("Tedavi Süresi (Seans Sayısı)")
        plt.xticks(rotation=45)
        plt.show()

    for col in ["Alerji", "KronikHastalik"]:
        top_categories = df[col].value_counts().index[:5]
        df_filtered = df[df[col].isin(top_categories)]
        plt.figure(figsize=(10, 5))
        sns.boxplot(x=col, y="TedaviSuresi_Sayi", data=df_filtered)
        plt.title(f"{col} (En Sık 5 Kategori) ve Tedavi Süresi Dağılımı")
        plt.xlabel(col)
        plt.ylabel("Tedavi Süresi (Seans Sayısı)")
        plt.xticks(rotation=45)
        plt.show()

# Kategorik verileri standartize ediyoruz.
def encode_and_scale(df, kategorik_sutunlar, sayisal_sutunlar):
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoded = encoder.fit_transform(df[kategorik_sutunlar])
    encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(kategorik_sutunlar))
    df = pd.concat([df.reset_index(drop=True), encoded_df], axis=1)
    df = df.drop(columns=kategorik_sutunlar)
    scaler = StandardScaler()
    df[sayisal_sutunlar] = scaler.fit_transform(df[sayisal_sutunlar])
    #encode edilen sütunları kontrol etmek için yazdırıyoruz.
    print("Encode edilen sütunlar:", list(encoded_df.columns))
    print(df.head())
    return df

# Ana fonksiyonu tanımlıyoruz ve tüm adımları burada çağırıyoruz.
def main():
    df = load_data('veri.xlsx')
    initial_exploration(df)
    df = clean_data(df)
    df = extract_numeric_treatment(df)
    visualize_data(df)
    kategorik_sutunlar = ["Cinsiyet", "KanGrubu", "Uyruk", "Bolum"]
    sayisal_sutunlar = ["Yas", "TedaviSuresi_Sayi"]
    df = encode_and_scale(df, kategorik_sutunlar, sayisal_sutunlar)

if __name__ == "__main__":
    main()