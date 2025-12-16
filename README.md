# Farm to Feed Shopping Basket Recommendation Challenge

## Can you predict future shopping baskets to recommend better fresh produce purchases?   

Farm To Feed connects farmers, businesses and consumers with odd-looking fruits and vegetables that would otherwise go to waste. By selling otherwise wasted fresh produce, Farm to Feed is reducing food waste, boosting farmer incomes, and making fresh, nutritious produce more accessible to all.

To help Farm to Feed sell more odd produce, your challenge is to help build a recommender system for their app. Using historical transaction data, can you build a machine learning solution that:

Generates a likelihood of purchase in 7 and 14 days for each product Recommends the quantity of each product that a customer will purchase Your solution will help Farm to Feed move surplus and underutilised produce efficiently, reduce food waste, and expand market access for smallholder farmers, while improving operations, marketing, and sales for the business

### About Digital Africa

Launched in 2018, the Digital Africa initiative's mission is to strengthen the capacity of African digital entrepreneurs to design and deploy disruptive innovations at scale to serve the real economy. The initiative brings together a range of partners of all nationalities committed to African digital entrepreneurs, at the forefront of which is the French Development Agency (AFD).

### About Farm to Feed

Farm to Feed is a Kenyan tech enabled company dedicated to creating reliable market access for smallholder farmers while reducing food loss across the supply chain. Many farmers struggle to sell their produce consistently due to volatile demand, fragmented markets, and strict cosmetic standards. Farm to Feed bridges this gap by sourcing both imperfect and standard-grade produce directly from farmers and providing them with a stable, fairly priced, and immediate market. This model increases farmer incomes, reduces waste, and strengthens local food systems.

Farm to Feed uses inhouse build digital system, such as mobile app, ERP and e-commerce platform to source produce and supply to commercial kitchens. The platform streamlines ordering, pricing, and deliveries, making procurement easier for commercial kitchens while ensuring transparency and traceability. By combining technology, logistics, and farmer partnerships, Farm to Feed is building a more efficient, inclusive, and sustainable food supply chain for Kenya.

### Evaluation   
This challenge use multi-metric evaluation. There are two error metrics: Area Under the Curve (AUC) and Mean Absolute Error (MAE).

### Your score on the leaderboard is the weighted average of the two metrics:

AUC (50%): is used for balanced binary class classification. MAE (50%): measures the average magnitude of errors between predicted and actual values. This metric is less sensitive to outliers compared to other error metrics such as Mean Squared Error (MSE). Your submission file should look like this (numbers used to show format only)

```Py
ID Target_purchase_next_1w Target_qty_next_1w Target_purchase_next_2w Target_qty_next_2w

438_278_20250922 0.45 3.4 0.56 4.7

367_179_20250922 0.05 0.21 0.10 0.3
```
Where Target_purchase_next_1w and Target_purchase_2w are the probabilities of purchase within the next week and next two weeks respectively.

Target_qty_next_1w and Target_qty_next_2w are the corresponding predicted quantities for each SKU.

## Project Structure

- **data/**: Contains the dataset files (`Train.csv`, `Test.csv`, `customer_data.csv`, `sku_data.csv`, `SampleSubmission.csv`).
- **notebooks/**: Contains Jupyter notebooks (e.g., `grind.ipynb`).
- **scripts/**: Contains Python scripts for data inspection and checking (`inspect_data.py`, `check_dates.py`, `check_test_weeks.py`).
- **docs/**: Contains documentation files (`variable_description.pdf`, `New Text Document.md`).
- **submissions/**: Directory for storing generated submission files.

## Usage

- The scripts and notebooks have been updated to reference the data in the `data/` directory.
- Generated submissions will be saved to the `submissions/` directory.

```
	Benchmark	0.908653632

Target 2 WAUC	0.963022247	
Target 1 W Qty MAE	0.364234692	
Target 2 W Qty MAE	0.611052962	
Target 1 WAUC	0.967602918
```

[link to zindi competition page](https://zindi.africa/competitions/farm-to-feed-shopping-basket-recommendation-challenge)
