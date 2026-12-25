"""Kural tabanlı ana/alt kategori eşleştirme ve marka standardizasyonu.

Kategori bilgisi kaynakta varsa (Olist) eşleme tablosu, yoksa (Trendyol seti,
UCI) ürün adındaki anahtar kelimeler kullanılır. Hiçbir kural tutmazsa
"Diğer" atanır; kategori tahmin edilerek uydurulmaz.
"""
from __future__ import annotations

import re

import pandas as pd

DIGER = "Diğer"

# Olist İngilizce kategori -> (ana kategori, alt kategori)
OLIST_MAP = {
    "agro_industry_and_commerce": (DIGER, "Tarım ve Sanayi"),
    "air_conditioning": ("Küçük Ev Aletleri", "İklimlendirme"),
    "art": ("Oyuncak ve Hobi", "Sanat"),
    "arts_and_craftmanship": ("Oyuncak ve Hobi", "El Sanatları"),
    "audio": ("Elektronik", "Ses Sistemleri"),
    "auto": ("Otomotiv", "Oto Aksesuar"),
    "baby": ("Anne ve Bebek", "Bebek Ürünleri"),
    "bed_bath_table": ("Ev ve Yaşam", "Ev Tekstili"),
    "books_general_interest": ("Kitap, Müzik ve Film", "Kitap"),
    "books_imported": ("Kitap, Müzik ve Film", "Kitap"),
    "books_technical": ("Kitap, Müzik ve Film", "Kitap"),
    "cds_dvds_musicals": ("Kitap, Müzik ve Film", "Müzik ve Film"),
    "christmas_supplies": ("Ev ve Yaşam", "Yılbaşı ve Parti"),
    "cine_photo": ("Elektronik", "Foto ve Kamera"),
    "computers": ("Bilgisayar", "Bilgisayar"),
    "computers_accessories": ("Bilgisayar", "Bilgisayar Aksesuarları"),
    "consoles_games": ("Elektronik", "Oyun ve Konsol"),
    "construction_tools_construction": ("Yapı Market ve Bahçe", "Yapı Malzemeleri"),
    "construction_tools_lights": ("Yapı Market ve Bahçe", "Aydınlatma"),
    "construction_tools_safety": ("Yapı Market ve Bahçe", "İş Güvenliği"),
    "cool_stuff": (DIGER, "İlginç Ürünler"),
    "costruction_tools_garden": ("Yapı Market ve Bahçe", "Bahçe"),
    "costruction_tools_tools": ("Yapı Market ve Bahçe", "El Aletleri"),
    "diapers_and_hygiene": ("Anne ve Bebek", "Bez ve Hijyen"),
    "drinks": ("Süpermarket", "İçecek"),
    "dvds_blu_ray": ("Kitap, Müzik ve Film", "Müzik ve Film"),
    "electronics": ("Elektronik", "Elektronik"),
    "fashio_female_clothing": ("Giyim ve Moda", "Kadın Giyim"),
    "fashion_bags_accessories": ("Giyim ve Moda", "Çanta ve Aksesuar"),
    "fashion_childrens_clothes": ("Giyim ve Moda", "Çocuk Giyim"),
    "fashion_male_clothing": ("Giyim ve Moda", "Erkek Giyim"),
    "fashion_shoes": ("Giyim ve Moda", "Ayakkabı"),
    "fashion_sport": ("Spor ve Outdoor", "Spor Giyim"),
    "fashion_underwear_beach": ("Giyim ve Moda", "İç Giyim ve Plaj"),
    "fixed_telephony": ("Elektronik", "Telefon"),
    "flowers": ("Ev ve Yaşam", "Çiçek"),
    "food": ("Süpermarket", "Gıda"),
    "food_drink": ("Süpermarket", "Gıda"),
    "furniture_bedroom": ("Mobilya", "Yatak Odası"),
    "furniture_decor": ("Ev ve Yaşam", "Dekorasyon"),
    "furniture_living_room": ("Mobilya", "Oturma Odası"),
    "furniture_mattress_and_upholstery": ("Mobilya", "Yatak ve Döşeme"),
    "gaming_pc": ("Bilgisayar", "Oyuncu Bilgisayarı"),
    "garden_tools": ("Yapı Market ve Bahçe", "Bahçe"),
    "health_beauty": ("Kozmetik ve Kişisel Bakım", "Sağlık ve Güzellik"),
    "home_appliances": ("Küçük Ev Aletleri", "Ev Aletleri"),
    "home_appliances_2": ("Küçük Ev Aletleri", "Ev Aletleri"),
    "home_comfort_2": ("Ev ve Yaşam", "Ev Konforu"),
    "home_confort": ("Ev ve Yaşam", "Ev Konforu"),
    "home_construction": ("Yapı Market ve Bahçe", "Yapı Malzemeleri"),
    "housewares": ("Ev ve Yaşam", "Ev Gereçleri"),
    "industry_commerce_and_business": (DIGER, "Tarım ve Sanayi"),
    "kitchen_dining_laundry_garden_furniture": ("Mobilya", "Mutfak ve Bahçe Mobilyası"),
    "la_cuisine": ("Ev ve Yaşam", "Mutfak ve Sofra"),
    "luggage_accessories": ("Giyim ve Moda", "Çanta ve Aksesuar"),
    "market_place": (DIGER, "Pazar Yeri"),
    "music": ("Kitap, Müzik ve Film", "Müzik ve Film"),
    "musical_instruments": ("Oyuncak ve Hobi", "Müzik Aletleri"),
    "office_furniture": ("Mobilya", "Ofis Mobilyası"),
    "party_supplies": ("Ev ve Yaşam", "Yılbaşı ve Parti"),
    "perfumery": ("Kozmetik ve Kişisel Bakım", "Parfüm"),
    "pet_shop": ("Evcil Hayvan", "Evcil Hayvan Ürünleri"),
    "portable_kitchen_and_food_preparation_appliances": ("Küçük Ev Aletleri", "Mutfak Aletleri"),
    "security_and_services": (DIGER, "Güvenlik"),
    "signaling_and_security": (DIGER, "Güvenlik"),
    "small_appliances": ("Küçük Ev Aletleri", "Küçük Ev Aletleri"),
    "small_appliances_home_oven_and_coffee": ("Küçük Ev Aletleri", "Fırın ve Kahve"),
    "sports_leisure": ("Spor ve Outdoor", "Spor ve Eğlence"),
    "stationery": ("Kırtasiye ve Ofis", "Kırtasiye"),
    "tablets_printing_image": ("Bilgisayar", "Tablet ve Baskı"),
    "telephony": ("Elektronik", "Telefon"),
    "toys": ("Oyuncak ve Hobi", "Oyuncak"),
    "watches_gifts": ("Giyim ve Moda", "Saat ve Hediyelik"),
}

BEBEK_MARKALARI = (
    "ebebek", "philips avent", "chicco", "baby", "lansinoh", "fisher price", "bebetto",
    "maxi-cosi", "joie", "weewell", "sevi bebe", "tombik", "momy", "papulin", "kraft",
    "oioi", "babyjem", "babyhope", "kanz", "igor", "little", "dolu", "hopfrög",
)

# Sıra önemlidir: ilk eşleşen kural uygulanır. (ana, alt, düzenli ifade)
TR_RULES = [
    ("Kozmetik ve Kişisel Bakım", "Parfüm ve Bakım", r"\b(parfüm|edt|edp|deodorant|krem|şampuan|losyon)"),
    ("Anne ve Bebek", "Bebek Ürünleri", r"\b(bebek|biberon|emzik|mama|alıştırma|bebe)"),
    ("Spor ve Outdoor", "Taraftar Ürünleri", r"\b(galatasaray|fenerbahçe|forma)"),
    ("Spor ve Outdoor", "Spor Giyim", r"\b(eşofman|tayt|koşu|antrenman|outdoor|trekking|yürüyüş|training|running|futbol|krampon|halı saha)"),
    ("Giyim ve Moda", "Ayakkabı", r"\b(ayakkabı|ayakkabısı|sneaker|bot|çizme|sandalet|terlik|babet|topuklu|loafer|postal)"),
    ("Giyim ve Moda", "Plaj Giyim", r"\b(bikini|mayo|deniz şortu|pareo|plaj)"),
    ("Giyim ve Moda", "İç Giyim", r"\b(sütyen|külot|slip|boxer|atlet|bralet|korse|korseli|jartiyer|fanila|hipster|brazilian|string|büstiyer|body)"),
    ("Giyim ve Moda", "Çorap", r"\b(çorap|çorabı|külotlu|soket)"),
    ("Giyim ve Moda", "Pijama ve Ev Giyimi", r"\b(pijama|gecelik|sabahlık|ev giyim)"),
    ("Giyim ve Moda", "Dış Giyim", r"\b(mont|ceket|kaban|parka|yelek|trençkot|palto|yağmurluk|rüzgarlık|blazer)"),
    ("Giyim ve Moda", "Pantolon ve Jean", r"\b(pantolon|jean|jeans|şort|bermuda|jogger|denim)"),
    ("Giyim ve Moda", "Gömlek", r"\b(gömlek)"),
    ("Giyim ve Moda", "Sweatshirt ve Kazak", r"\b(sweatshirt|sweat|kazak|hırka|triko|polar|süveter)"),
    ("Giyim ve Moda", "Tişört", r"\b(tişört|t-shirt|tshirt|polo|bluz|crop|üst\b)"),
    ("Giyim ve Moda", "Elbise ve Etek", r"\b(elbise|etek|tulum)"),
    ("Giyim ve Moda", "Takım Elbise", r"\b(takım elbise|smokin)"),
    ("Giyim ve Moda", "Çanta ve Aksesuar", r"\b(çanta|çantası|cüzdan|kemer|şapka|bere|atkı|eldiven|kravat|gözlük|şal|kartlık|valiz|bavul|kol düğmesi|sırt çanta)"),
]

UCI_RULES = [
    ("Ev ve Yaşam", "Yılbaşı ve Parti", r"\b(CHRISTMAS|XMAS|EASTER|PARTY|BIRTHDAY|BUNTING|GARLAND|WREATH|ADVENT|BAUBLE|BAUBLES|RIBBONS)\b"),
    ("Ev ve Yaşam", "Aydınlatma ve Mum", r"\b(CANDLE|CANDLES|LIGHT|LIGHTS|LANTERN|LAMP|T-LIGHT|INCENSE|SCENTED)\b"),
    ("Giyim ve Moda", "Takı ve Aksesuar", r"\b(NECKLACE|BRACELET|EARRINGS|RING|BROOCH|BEAD|JEWEL|EARRING|NECKL|PEARL|HOOP|DIAMANTE|CHARM|HAIR|SCARF|HAT|GLOVES|UMBRELLA)\b"),
    ("Giyim ve Moda", "Çanta ve Aksesuar", r"\b(BAG|PURSE|WALLET|LUGGAGE|BACKPACK|SHOPPER)\b"),
    ("Ev ve Yaşam", "Mutfak ve Sofra", r"\b(MUG|CUP|BOWL|PLATE|CUTLERY|TEA|COFFEE|CAKE|JAR|BOTTLE|KITCHEN|BAKING|LUNCH|TRAY|TEAPOT|GLASS|JUG|NAPKIN|APRON|DINNER|EGG|PANTRY|SPOON|COASTER|DISH|PAN|SUGAR|FRUITBOWL|CANDLESTICK|BUTTER|MILK)\b"),
    ("Kırtasiye ve Ofis", "Kırtasiye ve Kart", r"\b(CARD|CARDS|PAPER|WRAP|NOTEBOOK|PENCIL|PENCILS|PEN|STICKER|STICKERS|JOURNAL|TAPE|RIBBON|ENVELOPE|CALENDAR|TISSUE|RULER|SCISSOR|ALBUM|PATCHES)\b"),
    ("Oyuncak ve Hobi", "Oyuncak ve Hobi", r"\b(TOY|GAME|DOLL|DOLLY|PUZZLE|CRAFT|KIT|SEWING|PAINT|PLAYHOUSE|SPACEBOY|JIGSAW|SKIPPING|DOMINOES|BINGO)\b"),
    ("Yapı Market ve Bahçe", "Bahçe", r"\b(GARDEN|PLANT|FLOWER POT|WATERING|BIRD|GNOME|PARASOL)\b"),
    ("Ev ve Yaşam", "Ev Tekstili", r"\b(CUSHION|BLANKET|TOWEL|QUILT|THROW|RUG|DOORMAT|CURTAIN|HOT WATER BOTTLE|COVER)\b"),
    ("Ev ve Yaşam", "Saklama ve Düzenleme", r"\b(BOX|TIN|TINS|BASKET|STORAGE|HOOK|HOLDER|DRAWER|CABINET|RACK|HANGER|STAND|CASES|BOXES|CONTAINER|CHESTS|TRINKET)\b"),
    ("Ev ve Yaşam", "Dekorasyon", r"\b(DECORATION|FRAME|MIRROR|CLOCK|SIGN|WALL|HANGING|HEART|VINTAGE|ORNAMENT|PICTURE|ART|MAGNET|MAGNETS|DOOR|VASE|WOODEN|METAL|CERAMIC|ZINC|TILE|PHOTOFRAME|WINDMILL|FELT)\b"),
]

BRAND_FIXES = {
    "altınyıldız classıcs": "Altınyıldız Classics",
    "adidas": "Adidas",
    "lumberjack": "Lumberjack",
    "maxi-cosi": "Maxi-Cosi",
    "maxi̇-cosi̇": "Maxi-Cosi",
    "fısher prıce": "Fisher-Price",
    "u.s. polo assn.": "U.S. Polo Assn.",
    "gsstore": "GSStore",
    "ıgor": "Igor",
    "only": "Only",
    "jjxx": "JJXX",
    "weewell": "Weewell",
    "momy": "Momy",
    "hopfrög": "Hopfrög",
    "polaris 5 nokta": "Polaris",
    "galatasaray": "GSStore",
    "genel markalar": None,
}


def tr_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def standardize_brand(brand) -> str | None:
    """Boşlukları temizler ve bilinen yazım farklarını tek biçime indirir."""
    if brand is None or pd.isna(brand):
        return None
    cleaned = re.sub(r"\s+", " ", str(brand)).strip()
    if not cleaned:
        return None
    key = tr_lower(cleaned)
    if key in BRAND_FIXES:
        return BRAND_FIXES[key]
    return cleaned


def _apply_rules(text: str, rules) -> tuple[str, str]:
    for ana, alt, pattern in rules:
        if re.search(pattern, text):
            return ana, alt
    return DIGER, DIGER


def categorize_tr(name: str, brand: str | None = None) -> tuple[str, str]:
    text = tr_lower(str(name))
    brand_l = tr_lower(str(brand)) if brand else ""
    if any(b in brand_l for b in BEBEK_MARKALARI):
        return "Anne ve Bebek", "Bebek Ürünleri"
    return _apply_rules(text, TR_RULES)


def categorize_uci(description) -> tuple[str, str]:
    if description is None or pd.isna(description):
        return DIGER, DIGER
    return _apply_rules(str(description).upper(), UCI_RULES)


def categorize_olist(category_en) -> tuple[str, str]:
    if category_en is None or pd.isna(category_en):
        return DIGER, DIGER
    return OLIST_MAP.get(str(category_en), (DIGER, DIGER))
