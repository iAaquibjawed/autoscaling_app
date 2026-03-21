class CreateModelMetrics < ActiveRecord::Migration[8.1]
  def change
    create_table :model_metrics do |t|
      t.string :ml_model
      t.float :mae
      t.float :rmse
      t.float :precision_score
      t.float :recall_score
      t.float :f1_score
      t.integer :training_samples
      t.string :status
      t.boolean :deployed

      t.timestamps
    end
  end
end
