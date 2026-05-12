import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Загрузка и первичная подготовка данных
df = pd.read_csv('test_dataset.csv')

# Расчет производных метрик для выявления аномалий
df['net_margin'] = df['net_profit'] / df['revenue']
df['rev_per_head'] = df['revenue'] / df['headcount']
df['tax_rate'] = df['taxes_paid'] / df['operating_profit']
df['div_to_profit'] = df['dividends_paid'] / df['net_profit']

# --- ГИПОТЕЗА 1: Компании-транзиты (Высокая выручка на человека при низкой марже) ---
# Ищем компании, где выручка на 1 сотрудника аномально высока, а чистая прибыль стремится к нулю
transit_companies = df[(df['rev_per_head'] > df['rev_per_head'].quantile(0.95)) & 
                       (df['net_margin'] < 0.01)]

# --- ГИПОТЕЗА 2: Вывод активов (Дивиденды > Чистой прибыли) ---
# Компании, выплачивающие больше, чем зарабатывают
dividend_outflow = df[df['dividends_paid'] > df['net_profit']]

# --- ГИПОТЕЗА 3: Налоговая оптимизация ---
# Низкая налоговая нагрузка при высокой операционной прибыли (ниже 5% при норме ~20%)
tax_anomaly = df[(df['operating_profit'] > 0) & (df['tax_rate'] < 0.05)]

# --- ГИПОТЕЗА 4: Отраслевой дрифт (Анализ тренда 2023-2025) ---
sector_trend = df.groupby(['year', 'okved_section'])['net_margin'].median().unstack()

# 2. Визуализация ключевых находок
plt.style.use('seaborn-v0_8')
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# График 1: Распределение выручки на сотрудника (выявление выбросов)
sns.boxplot(x='okved_section', y='rev_per_head', data=df, ax=axes[0,0])
axes[0,0].set_title('Выручка на сотрудника по отраслям')
axes[0,0].set_yscale('log')
plt.setp(axes[0,0].get_xticklabels(), rotation=45)

# График 2: Дивиденды vs Чистая прибыль
axes[0,1].scatter(df['net_profit'], df['dividends_paid'], alpha=0.5)
axes[0,1].plot([0, df['net_profit'].max()], [0, df['net_profit'].max()], 'r--')
axes[0,1].set_title('Соотношение Дивиденды / Чистая прибыль')
axes[0,1].set_xlabel('Чистая прибыль')
axes[0,1].set_ylabel('Дивиденды')

# График 3: Налоговая нагрузка
sns.histplot(df[df['tax_rate'].between(0, 0.5)]['tax_rate'], bins=30, ax=axes[1,0])
axes[1,0].set_title('Распределение эффективной налоговой ставки')

# График 4: Тренд маржинальности по годам
sector_trend.plot(kind='line', marker='o', ax=axes[1,1])
axes[1,1].set_title('Медианная маржа по отраслям (2023-2025)')
axes[1,1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.show()

# 3. Вывод конкретных списков компаний для отчета
print("ТОП-5 подозрительных компаний (Транзиты):")
print(transit_companies[['company_id', 'company_name', 'rev_per_head', 'net_margin']].head())

print("\nКомпании с аномальными дивидендами (2025 год):")
print(dividend_outflow[dividend_outflow['year'] == 2025][['company_id', 'dividends_paid', 'net_profit']].head())