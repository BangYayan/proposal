package main

import (
	"encoding/json"
	"log"
	"net/http"

	"github.com/google/uuid"
	"github.com/streadway/amqp"
)

type Node struct {
	NodeID        string                 `json:"node_id"`
	NextNodeID    string                 `json:"next_node_id"`
	Conv2dCfg     map[string]any `json:"conv2d_cfg,omitempty"`
	ActivationCfg map[string]any `json:"activation_cfg,omitempty"`
	BnCfg         map[string]any `json:"bn_cfg,omitempty"`
	MaxPoolCfg    map[string]any `json:"max_pooling_cfg,omitempty"`
	DropoutCfg    map[string]any `json:"dropout_cfg,omitempty"`
}

type TrainRequest struct {
	UserID          string `json:"userId"`
	StartingNodeID  string `json:"startingNodeId"`
	ArchitectureNodes []Node `json:"architectureNodes"`
}

var rabbitConn *amqp.Connection
var rabbitCh *amqp.Channel

func main() {
	var err error
	rabbitConn, err = amqp.Dial("amqp://guest:guest@localhost:5672/")
	if err != nil {
		log.Fatal("RabbitMQ connect error:", err)
	}
	rabbitCh, err = rabbitConn.Channel()
	if err != nil {
		log.Fatal(err)
	}

	rabbitCh.QueueDeclare("training_queue", false, false, false, false, nil)

	http.HandleFunc("/train", handleTrain)
	log.Println("App running on port :8080")
	log.Fatal(http.ListenAndServe(":8080", nil))
}

func handleTrain(w http.ResponseWriter, r *http.Request) {
	var req TrainRequest
	err := json.NewDecoder(r.Body).Decode(&req)
	if err != nil {
		http.Error(w, "Bad request", 400)
		return
	}

	jobID := uuid.NewString()

	payload := map[string]interface{}{
		"jobId": jobID,
		"architectureNodes": req.ArchitectureNodes,
	}

	body, _ := json.Marshal(payload)

	err = rabbitCh.Publish("", "training_queue", false, false, amqp.Publishing{
		ContentType: "application/json",
		Body:        body,
	})
	if err != nil {
		http.Error(w, "Queue error", 500)
		return
	}

	json.NewEncoder(w).Encode(map[string]string{
		"jobId": jobID,
		"status": "queued",
	})
}
