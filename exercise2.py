import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from helper import fit_and_plot_linear, fit_and_plot_multi

df = pd.read_csv("Advertising.csv")
df.head()
df_results = pd.DataFrame(columns=['Predictor', 'R2 Train', 'R2 Test'])

# fit_and_plot_linear(df[["TV"]])
# fit_and_plot_linear(df[["Radio"]])
# fit_and_plot_linear(df[["Newspaper"]])

df_results.loc["model 1"] = "TV", fit_and_plot_linear(df[["TV"]])[0], fit_and_plot_linear(df[["TV"]])[1]
df_results.loc["model 2"] = "Radio", fit_and_plot_linear(df[["Radio"]])[0], fit_and_plot_linear(df[["Radio"]])[1]
df_results.loc["model 3"] = "Newspaper", fit_and_plot_linear(df[["Newspaper"]])[0], fit_and_plot_linear(df[["Newspaper"]])[1]
df_results.loc["model 4"] = "TV, Radio, Neswpaper", fit_and_plot_multi()[0], fit_and_plot_multi()[1]

# print(fit_and_plot_multi())
print(df_results)
# print(fit_and_plot_linear(df[["TV"]]))

