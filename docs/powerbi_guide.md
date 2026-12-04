# Power BI report guide

Built in the **Power BI service (browser)** from `exports/balaji_powerbi.xlsx`
(created by `make powerbi`). All cleaning is done in Python; Power BI only adds
relationships, DAX measures and visuals. All data is synthetic.

## 1. Tables in the workbook

| Sheet | Grain | Use |
| --- | --- | --- |
| dim_date | week | Calendar, fiscal year, festival weeks (includes 8 future weeks) |
| dim_product | SKU | Category, flavour, pack size, price, shelf life |
| dim_territory | territory | City, state, region, plant, lead time |
| dim_distributor | distributor | Territory, tier, onboarding date |
| fact_sales | week × territory × SKU | Units sold, cleaned demand, net sales, stock-out share, promotions |
| fact_distributor_weekly | week × distributor | Units, net sales, active SKUs, stock-out SKU-weeks |
| fact_backtest | model × origin × horizon × territory × SKU | Actual vs forecast for Champion and the moving-average baseline |
| fact_forecast | target week × territory × SKU | Next 4 weeks: forecast, 80% interval, model, review flag |
| fact_replenishment | distributor × SKU | Recommended order, safety stock, reorder point, alert status |

## 2. Relationships (many-to-one, single direction)

| From (many) | To (one) |
| --- | --- |
| fact_sales[week_start] | dim_date[week_start] |
| fact_sales[territory_id] | dim_territory[territory_id] |
| fact_sales[sku_id] | dim_product[sku_id] |
| fact_distributor_weekly[week_start] | dim_date[week_start] |
| fact_distributor_weekly[distributor_id] | dim_distributor[distributor_id] |
| fact_backtest[week_start] | dim_date[week_start] |
| fact_backtest[territory_id] | dim_territory[territory_id] |
| fact_backtest[sku_id] | dim_product[sku_id] |
| fact_forecast[target_week] | dim_date[week_start] |
| fact_forecast[territory_id] | dim_territory[territory_id] |
| fact_forecast[sku_id] | dim_product[sku_id] |
| fact_replenishment[distributor_id] | dim_distributor[distributor_id] |
| fact_replenishment[sku_id] | dim_product[sku_id] |
| dim_distributor[territory_id] | dim_territory[territory_id] |

## 3. DAX measures

Create a table called `_Measures` (or put them on fact_sales) and add:

```DAX
Units Sold = SUM ( fact_sales[units_sold] )

Demand (Cleaned) = SUM ( fact_sales[demand_clean] )

Net Sales = SUM ( fact_sales[net_sales_inr] )

Net Sales (Rs Cr) = DIVIDE ( [Net Sales], 10000000 )

Lost Demand % = DIVIDE ( [Demand (Cleaned)] - [Units Sold], [Demand (Cleaned)] )

Stock-out Rate =
DIVIDE (
    SUMX ( fact_sales, fact_sales[stockout_share] * fact_sales[n_distributors] ),
    SUM ( fact_sales[n_distributors] )
)

Promotion Week Share = AVERAGEX ( fact_sales, IF ( fact_sales[promotion_flag], 1, 0 ) )

Net Sales Prior Year =
CALCULATE (
    [Net Sales],
    FILTER ( ALL ( dim_date ), dim_date[year] = MAX ( dim_date[year] ) - 1 )
)

Net Sales YoY % = DIVIDE ( [Net Sales] - [Net Sales Prior Year], [Net Sales Prior Year] )

WAPE = DIVIDE ( SUM ( fact_backtest[abs_error] ), SUM ( fact_backtest[actual] ) )

Forecast Bias = DIVIDE ( SUM ( fact_backtest[error] ), SUM ( fact_backtest[actual] ) )

Forecast Units = SUM ( fact_forecast[forecast_units] )

Forecast Lower 80 = SUM ( fact_forecast[lower_80] )

Forecast Upper 80 = SUM ( fact_forecast[upper_80] )

Forecasts To Review = CALCULATE ( COUNTROWS ( fact_forecast ), fact_forecast[review_flag] = TRUE () )

Recommended Order Units = SUM ( fact_replenishment[recommended_order_units] )

Stock-out Risk Items =
CALCULATE (
    COUNTROWS ( fact_replenishment ),
    fact_replenishment[alert_status] IN { "Will stock out", "At risk" }
)

Excess Stock Items =
CALCULATE ( COUNTROWS ( fact_replenishment ), fact_replenishment[alert_status] = "Excess" )
```

Format WAPE, Forecast Bias, Lost Demand %, Stock-out Rate and YoY % as percentages.
`Net Sales YoY %` is meaningful when a full year is selected (2026 data ends in November).

## 4. Report pages

| Page | Visuals |
| --- | --- |
| 1. Executive overview | Cards: Net Sales (Rs Cr), Units Sold, Stock-out Rate, Lost Demand %. Line: Units Sold by week_start and category. Bar: Net Sales by state. Slicers: fiscal_year, category. |
| 2. Regions and distributors | Matrix: state × category share of Units Sold. Bar: Net Sales by territory. Table: distributors with Net Sales, active SKUs, stock-out SKU-weeks (from fact_distributor_weekly). |
| 3. Products | Bar: Units Sold by flavour and pack size. Scatter: Net Sales vs Stock-out Rate by SKU. Line: weekly Units Sold for a selected SKU with festival weeks (dim_date[is_festival_week]) as a legend. |
| 4. Forecast accuracy | Cards: WAPE and Forecast Bias for model = Champion, split = test. Clustered bar: WAPE by model and horizon. Bar: WAPE by category. Line: actual vs forecast by week_start for a selected territory and SKU. Slicers: model, split. |
| 5. Next 4 weeks and replenishment | Line with band: Forecast Units with Lower/Upper 80 by target_week. Table: fact_forecast rows where review_flag is true. Cards: Recommended Order Units, Stock-out Risk Items, Excess Stock Items. Table: fact_replenishment filtered to alert_status ≠ OK, sorted by projected_stock_at_arrival. |

Add a text box on page 1: "All data is synthetic and does not represent Balaji Wafers' actual business."
