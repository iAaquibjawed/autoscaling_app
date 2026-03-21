class CreateTrainingJobs < ActiveRecord::Migration[8.1]
  def change
    create_table :training_jobs do |t|
      t.string :status
      t.text :log_output
      t.integer :dataset_size
      t.datetime :started_at
      t.datetime :completed_at
      t.text :error_message

      t.timestamps
    end
  end
end
