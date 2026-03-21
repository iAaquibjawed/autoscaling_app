class CreatePredictions < ActiveRecord::Migration[8.1]
  def change
    create_table :predictions do |t|
      t.string :ml_model
      t.float :cpu_predicted
      t.float :memory_predicted
      t.string :scaling_decision
      t.float :confidence
      t.integer :forecast_horizon
      t.float :mae
      t.float :rmse
      t.text :shap_values

      t.timestamps
    end
  end
end
