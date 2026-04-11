# Sync ML model metrics from ml/models/metrics.json into the database.
# Run after training: rails db:seed

require "json"

metrics_path = Rails.root.join("ml", "models", "metrics.json")

if metrics_path.exist?
  metrics = JSON.parse(File.read(metrics_path))
  ModelMetric.delete_all

  metrics.each do |model_name, m|
    ModelMetric.create!(
      ml_model:         model_name,
      mae:              m["mae"].to_f,
      rmse:             m["rmse"].to_f,
      precision_score:  m["precision"].to_f,
      recall_score:     m["recall"].to_f,
      f1_score:         m["f1"].to_f,
      training_samples: m["training_samples"].to_i,
      status:           "trained",
      deployed:         m["deployed"] == true
    )
    puts "Seeded metrics for #{model_name}"
  end
else
  puts "metrics.json not found — inserting placeholder data so UI is not empty"

  [
    { name: "linear_regression", mae: 0.09211, rmse: 0.12844, p: 0.72, r: 0.70, f: 0.71, deployed: false },
    { name: "random_forest",     mae: 0.04872, rmse: 0.07231, p: 0.85, r: 0.83, f: 0.84, deployed: false },
    { name: "xgboost",           mae: 0.03941, rmse: 0.06012, p: 0.88, r: 0.87, f: 0.87, deployed: true  },
    { name: "lstm",              mae: 0.03614, rmse: 0.05499, p: 0.90, r: 0.89, f: 0.89, deployed: false },
  ].each do |m|
    ModelMetric.find_or_create_by!(ml_model: m[:name]) do |rec|
      rec.mae              = m[:mae]
      rec.rmse             = m[:rmse]
      rec.precision_score  = m[:p]
      rec.recall_score     = m[:r]
      rec.f1_score         = m[:f]
      rec.training_samples = 5846
      rec.status           = "placeholder"
      rec.deployed         = m[:deployed]
    end
    puts "Inserted placeholder for #{m[:name]}"
  end
end
