#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.statespace.sarimax import SARIMAX


# In[2]:


df = pd.read_csv(r"Nat_Gas.csv")


# In[3]:


df.head(10)


# In[4]:


(df.isnull().sum())


# In[5]:


type(df['Dates'])


# In[6]:


df['Dates'] = pd.to_datetime(df['Dates'])


# In[7]:


df.dtypes


# In[8]:


df = df.sort_values('Dates')
df.set_index('Dates', inplace = True)


# In[9]:


df.head()


# Visualization

# In[10]:


price = df['Prices']
dates = df.index


# In[11]:


rolling_price_6 = df['Prices'].rolling(6).mean()
rolling_price_12 = df['Prices'].rolling(12).mean()


### In[12]:
##
##
##plt.plot(dates, price, label = 'Price', color='blue')
##plt.plot(dates, rolling_price_6, label = 'Mean Price (6)', color = 'orange', linestyle='--')
##plt.plot(dates, rolling_price_12, label = 'Mean Price (12)', color = 'purple', linestyle='-')
##
##plt.ylabel('Prices')
##plt.xlabel('Dates')
##plt.title('Natural Gas Price')
##plt.legend()


# In[13]:


model = SARIMAX(df['Prices'],
               order=(1,1,1),
               seasonal_order=(1,1,1,12),
               enforce_stationarity=False,
               enforce_invertibility=False)


# In[14]:


results = model.fit()


# In[15]:


forecast = results.get_forecast(steps=12)
forecast_mean = forecast.predicted_mean
conf_int = forecast.conf_int()


# In[16]:


forecast_df = pd.DataFrame({
    'Forecasted Price': forecast_mean,
    'Lower CI': conf_int.iloc[:, 0],
    'Upper CI': conf_int.iloc[:, 1]
})
forecast_df.index.name = 'Dates'


### In[17]:
##
##
##plt.figure(figsize=(12, 6))
##df['Prices'].plot(label='Observed', color='blue')
##forecast_mean.plot(label='Forecast', color='orange')
##plt.fill_between(forecast_mean.index, 
##                 conf_int.iloc[:, 0], 
##                 conf_int.iloc[:, 1], 
##                 color='orange', alpha=0.2)
##plt.title('SARIMA Forecast of Natural Gas Prices')
##plt.xlabel('Date')
##plt.ylabel('Price')
##plt.legend()
##plt.show()


# In[18]:


def estimate_price(query_date: str) -> float:
    date = pd.to_datetime(query_date)
    if date in df.index:
        return df.loc[date, 'Prices']
    elif date in forecast_mean.index:
        return forecast_mean.loc[date]
    else:
        return f"Date out of supported range: {df.index.min().date()} to {forecast_mean.index.max().date()}"


# In[19]:

##
##print(estimate_price('2023-06-30'))  # Historical
##print(estimate_price('2025-05-31'))  # Forecasted
##

# In[20]:


forecast_df.to_csv('forecasted_gas_prices.csv')


# In[ ]:




